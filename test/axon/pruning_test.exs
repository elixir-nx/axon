defmodule Axon.PruningTest do
  use Axon.Case, async: true

  doctest Axon.Pruning

  alias Axon.ModelState
  alias Axon.Pruning

  defmodule InDefn do
    import Nx.Defn

    defn global_mask(model_state), do: Axon.Pruning.magnitude_mask(model_state, 0.5)

    defn dense_mask(model_state), do: Axon.Pruning.magnitude_mask(model_state, 0.0)

    defn tensor_mask(model_state),
      do: Axon.Pruning.magnitude_mask(model_state, 0.5, scope: :tensor)

    defn apply_mask(model_state, mask), do: Axon.Pruning.apply_mask(model_state, mask)

    defn prune(model_state), do: Axon.Pruning.prune(model_state, 0.5)

    defn prune_again(model_state, mask),
      do: Axon.Pruning.prune(model_state, 0.5, previous_mask: mask)

    defn tensor_mask_again(model_state, mask),
      do: Axon.Pruning.magnitude_mask(model_state, 0.5, scope: :tensor, previous_mask: mask)
  end

  @kernel Nx.tensor([[1.0, -8.0, 3.0, 0.5], [2.0, 7.0, -0.1, 4.0]])
  @kernel_mask Nx.tensor([[0, 1, 1, 0], [0, 1, 0, 1]], type: :u8)

  defp init(model, template, opts \\ []) do
    {init_fn, _} = Axon.build(model, opts)
    init_fn.(template, ModelState.empty())
  end

  defp dense_state do
    Axon.input("x", shape: {nil, 2})
    |> Axon.dense(4, name: "d")
    |> init(Nx.template({1, 2}, :f32))
    |> put_in([Access.key!(:data), "d", "kernel"], @kernel)
  end

  defp two_dense_state do
    Axon.input("x", shape: {nil, 4})
    |> Axon.dense(4, name: "d0")
    |> Axon.dense(4, name: "d1")
    |> init(Nx.template({1, 4}, :f32))
    |> put_in([Access.key!(:data), "d0", "kernel"], Nx.broadcast(0.1, {4, 4}))
    |> put_in([Access.key!(:data), "d1", "kernel"], Nx.broadcast(5.0, {4, 4}))
  end

  defp lstm_state do
    Axon.input("x", shape: {nil, 2, 3})
    |> Axon.lstm(4, name: "l")
    |> elem(0)
    |> init(Nx.template({1, 2, 3}, :f32))
  end

  describe "magnitude_mask/3" do
    test "prunes the smallest magnitudes of each tensor with scope: :tensor" do
      mask = Pruning.magnitude_mask(dense_state(), 0.5, scope: :tensor)

      assert %{"d" => %{"kernel" => kernel_mask}} = mask
      refute Map.has_key?(mask["d"], "bias")
      assert Nx.type(kernel_mask) == {:u, 8}
      assert Nx.shape(kernel_mask) == {2, 4}
      assert_equal(kernel_mask, @kernel_mask)
    end

    test "uses a single threshold across tensors with scope: :global" do
      mask = Pruning.magnitude_mask(two_dense_state(), 0.5, scope: :global)

      assert_equal(mask["d0"]["kernel"], Nx.broadcast(Nx.tensor(0, type: :u8), {4, 4}))
      assert_equal(mask["d1"]["kernel"], Nx.broadcast(Nx.tensor(1, type: :u8), {4, 4}))

      mask = Pruning.magnitude_mask(two_dense_state(), 0.5, scope: :tensor)

      assert_equal(Nx.sum(mask["d0"]["kernel"]), Nx.tensor(8))
      assert_equal(Nx.sum(mask["d1"]["kernel"]), Nx.tensor(8))
    end

    test "defaults to scope: :global" do
      assert_equal(
        Pruning.magnitude_mask(two_dense_state(), 0.5)["d0"]["kernel"],
        Nx.broadcast(Nx.tensor(0, type: :u8), {4, 4})
      )
    end

    test "prunes an exact number of entries when magnitudes tie" do
      state =
        put_in(dense_state(), [Access.key!(:data), "d", "kernel"], Nx.broadcast(1.0, {2, 4}))

      mask = Pruning.magnitude_mask(state, 0.25, scope: :tensor)
      assert_equal(Nx.sum(mask["d"]["kernel"]), Nx.tensor(8 - round(0.25 * 8)))

      mask = Pruning.magnitude_mask(state, 0.25, scope: :global)
      assert_equal(Nx.sum(mask["d"]["kernel"]), Nx.tensor(8 - round(0.25 * 8)))
    end

    test "keeps everything at sparsity 0 and nothing at sparsity 1" do
      for scope <- [:global, :tensor] do
        mask = Pruning.magnitude_mask(dense_state(), 0.0, scope: scope)
        assert Nx.type(mask["d"]["kernel"]) == {:u, 8}
        assert_equal(mask["d"]["kernel"], Nx.broadcast(Nx.tensor(1, type: :u8), {2, 4}))

        mask = Pruning.magnitude_mask(dense_state(), 1.0, scope: scope)
        assert Nx.type(mask["d"]["kernel"]) == {:u, 8}
        assert_equal(mask["d"]["kernel"], Nx.broadcast(Nx.tensor(0, type: :u8), {2, 4}))
      end
    end

    test "default filter selects kernels and skips norm parameters and state" do
      state =
        Axon.input("x", shape: {nil, 2})
        |> Axon.dense(4, name: "d")
        |> Axon.batch_norm(name: "bn")
        |> init(Nx.template({1, 2}, :f32), mode: :train)

      mask = Pruning.magnitude_mask(state, 0.5)

      assert Map.keys(mask) == ["d"]
      assert Map.keys(mask["d"]) == ["kernel"]

      pruned = Pruning.apply_mask(state, mask)
      assert_equal(pruned.data["bn"]["mean"], state.data["bn"]["mean"])
      assert_equal(pruned.data["bn"]["var"], state.data["bn"]["var"])
      assert_equal(pruned.data["bn"]["gamma"], state.data["bn"]["gamma"])
      assert_equal(pruned.data["d"]["bias"], state.data["d"]["bias"])
    end

    test "default filter includes numbered separable convolution kernels without biases" do
      for {op, shape, keys} <- [
            {:separable_conv2d, {1, 8, 8, 3}, ~w(kernel_1 kernel_2)},
            {:separable_conv3d, {1, 8, 8, 8, 3}, ~w(kernel_1 kernel_2 kernel_3)}
          ] do
        model = apply(Axon, op, [Axon.input("x", shape: shape), 2, [name: "d", kernel_size: 3]])
        state = init(model, Nx.template(shape, :f32))
        mask = Pruning.magnitude_mask(state, 0.5)
        assert Enum.sort(Map.keys(mask["d"])) == keys
      end
    end

    test "default filter selects composite recurrent kernels" do
      mask = Pruning.magnitude_mask(lstm_state(), 0.5)

      assert Map.keys(mask) == ["l"]
      assert Map.keys(mask["l"]) == ["hidden_kernel", "input_kernel"]
      assert Map.keys(mask["l"]["input_kernel"]) == ["wif", "wig", "wii", "wio"]
      assert Nx.type(mask["l"]["input_kernel"]["wii"]) == {:u, 8}
      assert Nx.shape(mask["l"]["input_kernel"]["wii"]) == {3, 4}
      assert Nx.shape(mask["l"]["hidden_kernel"]["whi"]) == {4, 4}
    end

    test "default filter ignores the names of layers and blocks" do
      block = Axon.block(&Axon.dense(&1, 4, name: "inner_kernel"), name: "outer_kernel")

      state =
        Axon.input("x", shape: {nil, 2})
        |> block.()
        |> Axon.dense(1, name: "head_kernel")
        |> init(Nx.template({1, 2}, :f32))

      mask = Pruning.magnitude_mask(state, 0.5)

      assert Map.keys(mask["head_kernel"]) == ["kernel"]
      assert Map.keys(mask["outer_kernel"]["inner_kernel"]) == ["kernel"]
    end

    test "prunes nested parameters of a state made with ModelState.new/1" do
      state =
        ModelState.new(%{
          "block_kernel" => %{
            "dense" => %{"kernel" => @kernel, "bias" => Nx.tensor([1.0])},
            "lstm" => %{"input_kernel" => %{"wii" => @kernel}}
          },
          "out_kernel" => %{"bias" => Nx.tensor([1.0])}
        })

      {pruned, mask} = Pruning.prune(state, 0.5, scope: :tensor)

      assert Map.keys(mask) == ["block_kernel"]
      assert Map.keys(mask["block_kernel"]["dense"]) == ["kernel"]
      assert_equal(mask["block_kernel"]["dense"]["kernel"], @kernel_mask)
      assert_equal(mask["block_kernel"]["lstm"]["input_kernel"]["wii"], @kernel_mask)
      assert Pruning.sparsity(pruned)["block_kernel"]["dense"]["kernel"] == 0.5
      assert Pruning.global_sparsity(pruned) == 8 / 18
    end

    test "skips tied and quantized leaves of a state made with ModelState.new/1" do
      quantized =
        Axon.Quantization.quantize_model_state(
          Axon.input("x", shape: {nil, 2}) |> Axon.dense(4, name: "d"),
          dense_state()
        )

      state =
        %{
          "a" => %{"kernel" => @kernel},
          "b" => %{"kernel" => @kernel},
          "q" => %{"kernel" => @kernel}
        }
        |> ModelState.new()
        |> ModelState.tie(["b", "kernel"], ["a", "kernel"])
        |> put_in([Access.key!(:data), "q", "kernel"], quantized.data["d"]["kernel"])

      assert Map.keys(Pruning.magnitude_mask(state, 0.5)) == ["a"]
      assert Map.keys(Pruning.sparsity(state)) == ["a"]
    end

    test "tells recurrent gates from layers named like them in a ModelState.new/1 state" do
      state =
        ModelState.new(%{
          "input_kernel" => %{"bias" => Nx.tensor([1.0]), "wii" => @kernel},
          "hidden_kernel" => %{"bias" => Nx.tensor([1.0])},
          "gru" => %{
            "input_kernel" => %{"wir" => @kernel},
            "hidden_kernel" => %{"whn" => @kernel}
          }
        })

      mask = Pruning.magnitude_mask(state, 0.5)

      assert Map.keys(mask["input_kernel"]) == ["wii"]
      refute Map.has_key?(mask, "hidden_kernel")
      assert Map.keys(mask["gru"]) == ["hidden_kernel", "input_kernel"]
    end

    test "accepts a custom :filter" do
      mask = Pruning.magnitude_mask(dense_state(), 0.5, filter: &match?(["d", "bias"], &1))

      assert Map.keys(mask["d"]) == ["bias"]
      assert Nx.shape(mask["d"]["bias"]) == {4}
    end

    test "returns an empty map when nothing matches the filter" do
      assert Pruning.magnitude_mask(dense_state(), 0.5, filter: fn _ -> false end) == %{}
      assert Pruning.magnitude_mask(ModelState.empty(), 0.5) == %{}
    end

    test "skips tied parameters" do
      state = ModelState.tie(two_dense_state(), ["d1", "kernel"], ["d0", "kernel"])

      mask = Pruning.magnitude_mask(state, 0.5, scope: :tensor, filter: fn _ -> true end)

      assert Map.keys(mask["d0"]) == ["bias", "kernel"]
      assert Map.keys(mask["d1"]) == ["bias"]
    end

    test "skips quantized parameters" do
      model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(4, name: "d")

      state =
        Axon.Quantization.quantize_model_state(model, init(model, Nx.template({1, 2}, :f32)))

      mask = Pruning.magnitude_mask(state, 0.5, filter: fn _ -> true end)

      assert Map.keys(mask["d"]) == ["bias"]
    end

    test "skips non-float parameters" do
      state =
        put_in(dense_state(), [Access.key!(:data), "d", "kernel"], Nx.iota({2, 4}, type: :s32))

      mask = Pruning.magnitude_mask(state, 0.5, filter: fn _ -> true end)

      assert Map.keys(mask["d"]) == ["bias"]
    end

    test "raises on invalid sparsity" do
      assert_raise ArgumentError,
                   "expected sparsity to be a number between 0 and 1, got: 1.5",
                   fn -> Pruning.magnitude_mask(dense_state(), 1.5) end

      assert_raise ArgumentError,
                   "expected sparsity to be a number between 0 and 1, got: -0.1",
                   fn -> Pruning.magnitude_mask(dense_state(), -0.1) end
    end

    test "raises on invalid options" do
      assert_raise ArgumentError,
                   "expected :scope to be :global or :tensor, got: :layer",
                   fn -> Pruning.magnitude_mask(dense_state(), 0.5, scope: :layer) end

      for filter <- [nil, :default, fn _, _ -> true end] do
        assert_raise ArgumentError, ~r/expected :filter to be an arity-1 function/, fn ->
          Pruning.magnitude_mask(dense_state(), 0.5, filter: filter)
        end
      end

      assert_raise ArgumentError, ~r/unknown keys \[:method\]/, fn ->
        Pruning.magnitude_mask(dense_state(), 0.5, method: :random)
      end
    end
  end

  describe "apply_mask/2" do
    test "zeroes masked entries and leaves everything else untouched" do
      state = dense_state()
      mask = %{"d" => %{"kernel" => @kernel_mask}}

      pruned = Pruning.apply_mask(state, mask)

      assert_equal(pruned.data["d"]["kernel"], Nx.select(@kernel_mask, @kernel, 0))
      assert Nx.type(pruned.data["d"]["kernel"]) == {:f, 32}
      assert_equal(pruned.data["d"]["bias"], state.data["d"]["bias"])
      assert pruned.parameters == state.parameters
      assert pruned.state == state.state
      assert pruned.frozen_parameters == state.frozen_parameters
    end

    test "works on a plain parameter map and ignores mask keys missing from it" do
      state = ModelState.freeze(two_dense_state(), &match?(["d0" | _], &1))
      mask = Pruning.magnitude_mask(two_dense_state(), 0.5, scope: :tensor)
      params = ModelState.trainable_parameters(state)

      masked = Pruning.apply_mask(params, mask)

      assert Map.keys(masked) == ["d1"]

      assert_equal(
        masked["d1"]["kernel"],
        Nx.select(mask["d1"]["kernel"], params["d1"]["kernel"], 0)
      )

      assert_equal(masked["d1"]["bias"], params["d1"]["bias"])
    end

    test "applies masks to composite parameters" do
      state = lstm_state()
      {pruned, mask} = Pruning.prune(state, 0.5, scope: :tensor)

      assert_equal(
        pruned.data["l"]["input_kernel"]["wii"],
        Nx.select(mask["l"]["input_kernel"]["wii"], state.data["l"]["input_kernel"]["wii"], 0)
      )

      assert_equal(pruned.data["l"]["bias"]["bi"], state.data["l"]["bias"]["bi"])
    end

    test "raises instead of broadcasting a mask of another shape" do
      mask = %{"d" => %{"kernel" => Nx.tensor([0, 1, 1, 0], type: :u8)}}

      message =
        "mask of shape {4} does not match the parameter of shape {2, 4}" <>
          ~s( at ["d", "kernel"])

      assert_raise ArgumentError, message, fn -> Pruning.apply_mask(dense_state(), mask) end
    end
  end

  describe "prune/3" do
    test "returns the pruned state and the mask" do
      state = dense_state()

      {pruned, mask} = Pruning.prune(state, 0.5)

      assert_equal(mask["d"]["kernel"], @kernel_mask)
      assert_equal(pruned.data["d"]["kernel"], Nx.select(@kernel_mask, @kernel, 0))
      assert_equal(pruned.data["d"]["bias"], state.data["d"]["bias"])
      assert pruned.parameters == state.parameters
    end

    test "works inside defn" do
      state = dense_state()

      assert_equal(InDefn.global_mask(state), Pruning.magnitude_mask(state, 0.5))
      assert_equal(InDefn.dense_mask(state), Pruning.magnitude_mask(state, 0.0))
      assert_equal(InDefn.tensor_mask(state), Pruning.magnitude_mask(state, 0.5, scope: :tensor))

      mask = Pruning.magnitude_mask(state, 0.5)
      assert_equal(InDefn.apply_mask(state, mask), Pruning.apply_mask(state, mask))

      {pruned, mask} = InDefn.prune(state)
      {expected_pruned, expected_mask} = Pruning.prune(state, 0.5)
      assert_equal(pruned, expected_pruned)
      assert_equal(mask, expected_mask)
    end
  end

  describe "iterative pruning with :previous_mask" do
    defp two_kernel_state do
      ModelState.new(%{
        "a" => %{"kernel" => Nx.tensor([1.0, 2.0, 300.0, 400.0])},
        "b" => %{"kernel" => Nx.tensor([10.0, 20.0, 30.0, 40.0])}
      })
    end

    defp previous_mask do
      %{
        "a" => %{"kernel" => u8([1, 1, 0, 0])},
        "b" => %{"kernel" => u8([1, 1, 1, 1])}
      }
    end

    defp u8(list), do: Nx.tensor(list, type: :u8)

    test "prunes a fraction of the remaining weights across the model" do
      # 6 weights remain, so 3 of them go. The large values which were
      # already pruned neither come back nor count towards the total.
      mask = Pruning.magnitude_mask(two_kernel_state(), 0.5, previous_mask: previous_mask())

      assert_equal(mask["a"]["kernel"], u8([0, 0, 0, 0]))
      assert_equal(mask["b"]["kernel"], u8([0, 1, 1, 1]))
    end

    test "prunes a fraction of the remaining weights of each tensor" do
      mask =
        Pruning.magnitude_mask(two_kernel_state(), 0.5,
          scope: :tensor,
          previous_mask: previous_mask()
        )

      assert_equal(mask["a"]["kernel"], u8([0, 1, 0, 0]))
      assert_equal(mask["b"]["kernel"], u8([0, 0, 1, 1]))
    end

    test "compounds over successive calls to prune/3" do
      {pruned, first} = Pruning.prune(dense_state(), 0.5, filter: &match?(["d", "kernel"], &1))

      # Give the pruned entries the largest magnitudes of the tensor
      regrown =
        update_in(
          pruned,
          [Access.key!(:data), "d", "kernel"],
          &Nx.select(first["d"]["kernel"], &1, 100.0)
        )

      {pruned, second} =
        Pruning.prune(regrown, 0.5,
          filter: &match?(["d", "kernel"], &1),
          previous_mask: first
        )

      expected = u8([[0, 1, 0, 0], [0, 1, 0, 0]])

      assert_equal(second["d"]["kernel"], expected)
      assert_equal(pruned.data["d"]["kernel"], Nx.select(expected, @kernel, 0))
    end

    test "rounds halves up on both the first round and later rounds" do
      state = ModelState.new(%{"d" => %{"kernel" => Nx.tensor([1.0, 2.0, 3.0, 4.0, 5.0])}})
      expected = %{"d" => %{"kernel" => u8([0, 0, 0, 1, 1])}}
      assert_equal(Pruning.magnitude_mask(state, 0.5), expected)
      dense = Pruning.magnitude_mask(state, 0)
      assert_equal(InDefn.tensor_mask_again(state, dense), expected)
    end

    test "rejects a previous mask with a mismatched shape" do
      assert_raise ArgumentError, ~r/does not match the parameter/, fn ->
        Pruning.prune(two_kernel_state(), 0.5, previous_mask: %{"a" => %{"kernel" => u8([1])}})
      end
    end

    test "keeps the previous mask at sparsity 0" do
      for scope <- [:global, :tensor] do
        mask =
          Pruning.magnitude_mask(two_kernel_state(), 0.0,
            scope: scope,
            previous_mask: previous_mask()
          )

        assert_equal(mask, previous_mask())
      end
    end

    test "preserves the previous mask of parameters a new filter leaves out" do
      previous = Map.take(previous_mask(), ["a"])

      {pruned, mask} =
        Pruning.prune(two_kernel_state(), 0.5,
          filter: &match?(["b", "kernel"], &1),
          previous_mask: previous
        )

      assert_equal(mask["a"]["kernel"], u8([1, 1, 0, 0]))
      assert_equal(mask["b"]["kernel"], u8([0, 0, 1, 1]))
      assert_equal(pruned.data["a"]["kernel"], Nx.tensor([1.0, 2.0, 0.0, 0.0]))

      mask =
        Pruning.magnitude_mask(two_kernel_state(), 0.5,
          filter: fn _ -> false end,
          previous_mask: previous
        )

      assert_equal(mask, previous)
    end

    test "takes a mask which is a dynamic argument inside defn" do
      state = two_kernel_state()
      previous = previous_mask()

      {pruned, mask} = InDefn.prune_again(state, previous)
      {expected_pruned, expected_mask} = Pruning.prune(state, 0.5, previous_mask: previous)
      assert_equal(pruned, expected_pruned)
      assert_equal(mask, expected_mask)

      assert_equal(
        InDefn.tensor_mask_again(state, previous),
        Pruning.magnitude_mask(state, 0.5, scope: :tensor, previous_mask: previous)
      )
    end
  end

  describe "sparsity/1 and global_sparsity/1" do
    test "report zero sparsity for a dense state" do
      state = dense_state()

      assert Pruning.sparsity(state) == %{"d" => %{"kernel" => 0.0, "bias" => 1.0}}
      assert Pruning.global_sparsity(state) == 4 / 12
    end

    test "report the size-weighted fraction of zeros after pruning" do
      state = put_in(dense_state(), [Access.key!(:data), "d", "bias"], Nx.broadcast(1.0, {4}))
      {pruned, _mask} = Pruning.prune(state, 0.5, scope: :tensor)

      assert Pruning.sparsity(pruned) == %{"d" => %{"kernel" => 0.5, "bias" => 0.0}}
      assert Pruning.global_sparsity(pruned) == 4 / 12
    end

    test "handle composite parameters and empty states" do
      {pruned, _mask} = Pruning.prune(lstm_state(), 0.5, scope: :tensor)

      assert %{"l" => %{"input_kernel" => %{"wii" => 0.5}, "hidden_kernel" => %{"whi" => 0.5}}} =
               Pruning.sparsity(pruned)

      assert Pruning.global_sparsity(ModelState.empty()) == 0.0
    end
  end

  describe "masked_optimizer/2" do
    defp train(optimizer, model, state, iterations) do
      data =
        Stream.repeatedly(fn -> {Nx.broadcast(1.0, {2, 4}), Nx.broadcast(0.5, {2, 1})} end)

      %Axon.Loop.State{step_state: %{model_state: trained}} =
        model
        |> Axon.Loop.trainer(:mean_squared_error, optimizer)
        |> Axon.Loop.run(data, state, iterations: iterations)

      trained
    end

    defp pruned_model do
      model =
        Axon.input("x", shape: {nil, 4})
        |> Axon.dense(8, name: "d")
        |> Axon.dense(1, name: "out")

      state =
        model
        |> init(Nx.template({1, 4}, :f32))
        |> put_in([Access.key!(:data), "d", "kernel"], Nx.iota({4, 8}, type: :f32))

      {pruned, mask} = Pruning.prune(state, 0.5, filter: &match?(["d", "kernel"], &1))
      {model, pruned, mask}
    end

    test "keeps pruned parameters at zero while training" do
      {model, pruned, mask} = pruned_model()

      for optimizer <- [:adam, Polaris.Optimizers.sgd(learning_rate: 0.1)] do
        trained = train(Pruning.masked_optimizer(optimizer, mask), model, pruned, 5)

        assert_equal(
          Nx.select(mask["d"]["kernel"], 0, trained.data["d"]["kernel"]),
          Nx.broadcast(0.0, {4, 8})
        )

        assert_not_equal(trained.data["d"]["kernel"], pruned.data["d"]["kernel"])
        assert_not_equal(trained.data["d"]["bias"], pruned.data["d"]["bias"])
        assert Pruning.sparsity(trained)["d"]["kernel"] == Pruning.sparsity(pruned)["d"]["kernel"]
      end
    end

    test "an unmasked optimizer does not keep pruned parameters at zero" do
      {model, pruned, mask} = pruned_model()

      trained = train(:adam, model, pruned, 5)

      assert_not_equal(
        Nx.select(mask["d"]["kernel"], 0, trained.data["d"]["kernel"]),
        Nx.broadcast(0.0, {4, 8})
      )
    end

    test "keeps Adam's learning rate accessible to reduce_lr_on_plateau" do
      model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(1, name: "d", use_bias: false)
      x = Nx.tensor([[0.0, 0.0]])
      {pruned, mask} = Pruning.prune(init(model, x), 0.5)
      optimizer = Pruning.masked_optimizer(Polaris.Optimizers.adam(learning_rate: 0.01), mask)

      # Zero inputs keep the loss constant, triggering one reduction.
      result =
        model
        |> Axon.Loop.trainer(:mean_squared_error, optimizer, log: 0)
        |> Axon.Loop.reduce_lr_on_plateau("loss", patience: 1, factor: 0.5)
        |> Axon.Loop.run([{x, Nx.tensor([[1.0]])}], pruned, epochs: 3)

      assert_all_close(elem(result.step_state.optimizer_state, 0).scale, Nx.tensor(-0.005))
    end

    test "passes custom map state through to the optimizer on every step" do
      opt =
        {fn _ -> %{count: Nx.tensor(0)} end,
         fn g, %{count: n}, _ -> {g, %{count: Nx.add(n, 1)}} end}

      {init, step} = Pruning.masked_optimizer(opt, %{"w" => u8([1, 0])})
      params = %{"w" => Nx.tensor([1.0, 0.0])}
      {_, state} = step.(params, init.(params), params)
      {_, state} = step.(params, state, params)
      assert_equal(state.inner.count, Nx.tensor(2))
    end

    test "masks gradients before the optimizer computes norms over them" do
      mask = %{"w" => u8([1, 1, 0])}
      params = %{"w" => Nx.tensor([1.0, 1.0, 0.0])}
      grads = %{"w" => Nx.tensor([3.0, 4.0, 100.0])}

      {init_fn, update_fn} =
        Pruning.masked_optimizer(Polaris.Updates.clip_by_global_norm(max_norm: 1.0), mask)

      {updates, _state} = update_fn.(grads, init_fn.(params), params)

      # The norm is 5 without the pruned gradient and about 100 with it
      assert_all_close(updates["w"], Nx.tensor([0.6, 0.8, 0.0]))
    end

    test "masks updates the optimizer emits for pruned parameters" do
      mask = %{"w" => u8([1, 0, 1])}
      params = %{"w" => Nx.tensor([1.0, 0.0, 1.0])}

      ignore_grads =
        {fn _ -> %{} end,
         fn grads, state, _ -> {%{"w" => Nx.broadcast(1.0, grads["w"])}, state} end}

      {init_fn, update_fn} = Pruning.masked_optimizer(ignore_grads, mask)
      {updates, _state} = update_fn.(params, init_fn.(params), params)

      assert_equal(updates["w"], Nx.tensor([1.0, 0.0, 1.0]))
    end

    test "raises on an invalid optimizer" do
      message =
        "invalid optimizer :nope, expected an atom matching the name of an optimizer" <>
          " in Polaris.Optimizers or a tuple of {init_fn, update_fn}"

      assert_raise ArgumentError, message, fn -> Pruning.masked_optimizer(:nope, %{}) end

      for name <- [:module_info, :__info__] do
        assert_raise ArgumentError, ~r/invalid optimizer #{inspect(name)}/, fn ->
          Pruning.masked_optimizer(name, %{})
        end
      end
    end
  end
end

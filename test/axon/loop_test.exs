defmodule Axon.LoopTest do
  use Axon.Case, async: true
  import ExUnit.CaptureLog

  alias Axon.Loop
  alias Axon.Loop.State

  describe "factories" do
    test "loop/2 creates a basic loop with defaults" do
      step_fn = fn _, _ -> Nx.tensor(1) end

      assert %Loop{init: init_fn, step: update_fn} =
               Loop.loop(step_fn)

      assert_equal(init_fn.(Nx.tensor(1), %{}), %{})
      assert_equal(update_fn.({}, %{}), Nx.tensor(1))
    end

    test "trainer/3 returns a supervised training loop with basic case" do
      model = Axon.input("input", shape: {nil, 1})

      valid_axon_losses = [
        :binary_cross_entropy,
        :categorical_cross_entropy,
        :categorical_hinge,
        :hinge,
        :kl_divergence,
        :log_cosh,
        :mean_absolute_error,
        :mean_squared_error,
        :poisson,
        :soft_margin
      ]

      valid_axon_optimizers =
        Polaris.Optimizers.__info__(:functions)
        |> Enum.map(fn {k, _} -> k end)
        |> Enum.uniq()

      for loss <- valid_axon_losses do
        for optimizer <- valid_axon_optimizers do
          assert %Loop{init: init_fn, step: update_fn} =
                   Loop.trainer(model, loss, optimizer)

          assert %{model_state: %Axon.ModelState{}} =
                   pstate =
                   init_fn.({Nx.tensor([[1]]), Nx.tensor([[1]])}, Axon.ModelState.empty())

          assert %{model_state: %{}, y_true: tar, y_pred: pred} =
                   apply(Nx.Defn.jit(update_fn), [{Nx.tensor([[1]]), Nx.tensor([[1]])}, pstate])

          assert_equal(tar, Nx.tensor([[1]]))
          assert_equal(pred, Nx.tensor([[1]]))
        end
      end
    end

    test "trainer/3 returns a supervised training loop with custom loss" do
      model = Axon.input("input", shape: {nil, 1})
      custom_loss_fn = fn _, _ -> Nx.tensor(5.0, backend: Nx.Defn.Expr) end

      assert %Loop{init: init_fn, step: update_fn} =
               Loop.trainer(model, custom_loss_fn, :adam)

      assert %{model_state: %{}} =
               pstate = init_fn.({Nx.tensor([[1]]), Nx.tensor([[1]])}, Axon.ModelState.empty())

      assert %{model_state: %{}, y_true: tar, y_pred: pred, loss: loss} =
               apply(Nx.Defn.jit(update_fn), [{Nx.tensor([[1]]), Nx.tensor([[1]])}, pstate])

      assert_equal(tar, Nx.tensor([[1]]))
      assert_equal(pred, Nx.tensor([[1]]))
      assert_equal(loss, Nx.tensor(5.0))
    end

    test "trainer/3 passes the batch inputs to an arity-3 loss" do
      model = Axon.input("input", shape: {nil, 1})

      # the weight rides along in the inputs under its own key
      weighted_loss = fn y_true, y_pred, x ->
        Nx.mean(Nx.multiply(Nx.abs(Nx.subtract(y_true, y_pred)), x["weight"]))
      end

      assert %Loop{init: init_fn, step: update_fn} = Loop.trainer(model, weighted_loss, :sgd)

      inputs = %{"input" => Nx.tensor([[1.0], [1.0]]), "weight" => Nx.tensor([[1.0], [3.0]])}
      targets = Nx.tensor([[3.0], [3.0]])

      pstate = init_fn.({inputs, targets}, Axon.ModelState.empty())

      assert %{x: x, loss: loss} =
               apply(Nx.Defn.jit(update_fn), [{inputs, targets}, pstate])

      # errors of 2 weighted 1 and 3, averaged
      assert_equal(loss, Nx.tensor(4.0))
      assert_equal(x["weight"], Nx.tensor([[1.0], [3.0]]))
    end

    test "trainer/3 returns a supervised training loop with custom optimizer" do
      model = Axon.input("input", shape: {nil, 1})
      optimizer = Polaris.Optimizers.rmsprop(learning_rate: 1.0e-3)

      assert %Loop{init: init_fn, step: update_fn} =
               Loop.trainer(model, :mean_squared_error, optimizer)

      assert %{model_state: %{}} =
               pstate = init_fn.({Nx.tensor([[1]]), Nx.tensor([[1]])}, Axon.ModelState.empty())

      assert %{model_state: %{}, y_true: tar, y_pred: pred} =
               apply(Nx.Defn.jit(update_fn), [{Nx.tensor([[1]]), Nx.tensor([[1]])}, pstate])

      assert_equal(tar, Nx.tensor([[1]]))
      assert_equal(pred, Nx.tensor([[1]]))
    end

    test "trainer/3 returns a supervised training loop with custom model" do
      model = Axon.input("input", shape: {nil, 1}) |> Axon.build(mode: :train)

      assert %Loop{init: init_fn, step: update_fn} =
               Loop.trainer(model, :mean_squared_error, :adam)

      assert %{model_state: %{}} =
               pstate = init_fn.({Nx.tensor([[1]]), Nx.tensor([[1]])}, Axon.ModelState.empty())

      assert %{model_state: %{}, y_true: tar, y_pred: pred} =
               apply(Nx.Defn.jit(update_fn), [{Nx.tensor([[1]]), Nx.tensor([[1]])}, pstate])

      assert_equal(tar, Nx.tensor([[1]]))
      assert_equal(pred, Nx.tensor([[1]]))
    end

    test "trainer/3 returns a supervised training loop with multi-loss" do
      model =
        {Axon.input("input_0", shape: {nil, 1}), Axon.input("input_1", shape: {nil, 1})}
        |> Axon.container()

      assert %Loop{init: init_fn, step: update_fn} =
               Loop.trainer(model, [mean_squared_error: 0.5, mean_absolute_error: 0.5], :adam)

      assert %{model_state: %{}} =
               pstate =
               init_fn.(
                 {%{"input_0" => Nx.tensor([[2]]), "input_1" => Nx.tensor([[2]])},
                  {Nx.tensor([[2]]), Nx.tensor([[2]])}},
                 Axon.ModelState.empty()
               )

      assert %{model_state: %{}, y_true: tar, y_pred: pred, loss: loss} =
               apply(Nx.Defn.jit(update_fn), [
                 {%{"input_0" => Nx.tensor([[1]]), "input_1" => Nx.tensor([[1]])},
                  {Nx.tensor([[2]]), Nx.tensor([[2]])}},
                 pstate
               ])

      assert_equal(tar, {Nx.tensor([[2]]), Nx.tensor([[2]])})
      assert_equal(pred, {Nx.tensor([[1]]), Nx.tensor([[1]])})
      assert_equal(loss, Nx.tensor(1.0))
    end

    test "trainer/3 raises on bad inputs" do
      assert_raise ArgumentError, ~r/Invalid/, fn ->
        apply(Axon.Loop, :trainer, [:foo, :mean_squared_error, :adam])
      end

      assert_raise ArgumentError, ~r/Invalid/, fn ->
        apply(Axon.Loop, :trainer, [Axon.input("input", shape: {nil, 1}), :foo, :adam])
      end

      assert_raise ArgumentError, ~r/Invalid/, fn ->
        apply(Axon.Loop, :trainer, [
          Axon.input("input", shape: {nil, 1}),
          :mean_squared_error,
          :foo
        ])
      end
    end

    test "evaluator/1 returns a supervised evaluator loop" do
      inp = Nx.tensor([[1]])

      model = Axon.input("input", shape: {nil, 1}) |> Axon.dense(1)
      {init_fn, _} = Axon.build(model)

      model_state = init_fn.(inp, Axon.ModelState.empty())

      expected_pred = Axon.predict(model, model_state, inp)

      assert %Loop{init: init_fn, step: update_fn} =
               Loop.evaluator(model)

      assert %{model_state: _, y_true: _, y_pred: _} =
               pstate = init_fn.({Nx.tensor([[1]]), Nx.tensor([[2]])}, model_state)

      assert %{y_true: tar, y_pred: pred} =
               apply(Nx.Defn.jit(update_fn), [{Nx.tensor([[1]]), Nx.tensor([[2]])}, pstate])

      assert_equal(tar, Nx.tensor([[2]]))
      assert_equal(pred, expected_pred)
    end

    test "evaluator/1 runs a supervised evaluator loop" do
      inp = Nx.tensor([[1]])

      model = Axon.input("input", shape: {nil, 1}) |> Axon.dense(1)
      {init_fn, _} = Axon.build(model)

      model_state = init_fn.(inp, Axon.ModelState.empty())
      data = [{Nx.tensor([[1]]), Nx.tensor([[2]])}]

      assert %Loop{} = loop = Loop.evaluator(model)
      assert %Loop{} = loop = Loop.metric(loop, :mean_absolute_error)

      assert ExUnit.CaptureIO.capture_io(fn ->
               assert %State{metrics: %{0 => %{"mean_absolute_error" => _}}} =
                        Loop.run(loop, data, model_state)
             end) =~ "Iteration: 0, mean_absolute_error:"
    end

    test "eval_step/1 evaluates model on a single batch" do
      inp = Nx.tensor([0, 1, 0, 1, 0, 1]) |> Nx.new_axis(-1)
      tar = Nx.tensor([1, 0, 1, 0, 1, 0]) |> Nx.new_axis(-1)

      model = Axon.input("input", shape: {nil, 1}) |> Axon.dense(1)
      {init_fn, _} = Axon.build(model)

      model_state = init_fn.(inp, Axon.ModelState.empty())

      {init_fn, step_fn} = Axon.Loop.eval_step(model)
      pstate = apply(Nx.Defn.jit(init_fn), [{Nx.tensor([[1]]), Nx.tensor([[1]])}, model_state])

      # Older versions of the loop API had backend mismatches,
      # so just verify there was a successful result here
      assert %{y_true: _, y_pred: _} = apply(Nx.Defn.jit(step_fn), [{inp, tar}, pstate])
    end

    test "eval_step/1 evaluates models which output a container" do
      inp = Nx.tensor([[1.0]])
      tar = Nx.tensor([[2.0]])

      dense = Axon.input("input", shape: {nil, 1}) |> Axon.dense(1)

      model =
        Axon.container(%{
          logits: dense,
          maybe: Axon.input("optional", shape: {nil, 1}, optional: true) |> Axon.optional()
        })

      {init_fn, _} = Axon.build(model)
      model_state = init_fn.(%{"input" => inp}, Axon.ModelState.empty())

      {eval_init_fn, eval_step_fn} = Axon.Loop.eval_step(model)

      assert %{y_pred: %{logits: logits, maybe: %Axon.None{}}} =
               pstate = apply(Nx.Defn.jit(eval_init_fn), [{%{"input" => inp}, tar}, model_state])

      assert_equal(logits, Nx.tensor([[0.0]]))

      assert %{y_pred: %{logits: logits, maybe: %Axon.None{}}} =
               apply(Nx.Defn.jit(eval_step_fn), [{%{"input" => inp}, tar}, pstate])

      assert_equal(logits, Axon.predict(model, model_state, %{"input" => inp}).logits)
    end

    test "validate/4 works with models which output a container" do
      inp = Nx.tensor([[1.0]])
      tar = Nx.tensor([[2.0]])
      data = List.duplicate({inp, tar}, 2)

      model =
        Axon.input("input", shape: {nil, 1})
        |> Axon.dense(1)
        |> then(&Axon.container(%{logits: &1}))

      loss = fn y_true, %{logits: logits} ->
        Axon.Losses.mean_squared_error(y_true, logits, reduction: :mean)
      end

      metric = fn y_true, %{logits: logits} ->
        Axon.Metrics.mean_absolute_error(y_true, logits)
      end

      loop =
        model
        |> Axon.Loop.trainer(loss, :sgd)
        |> Axon.Loop.metric(metric, "mae")
        |> Axon.Loop.validate(model, data)

      ExUnit.CaptureIO.capture_io(fn ->
        assert %Axon.Loop.State{step_state: %{model_state: %Axon.ModelState{}}} =
                 Axon.Loop.run(loop, data, Axon.ModelState.empty(), epochs: 1)
      end)
    end

    test "dynamic loss scaling skips non-finite updates and resumes on the next batch" do
      model = Axon.input("input", shape: {nil, 1}) |> Axon.dense(1, kernel_initializer: :zeros)
      {init, step} = Loop.train_step(model, :mean_squared_error, :adam, loss_scale: :dynamic)
      input = Nx.tensor([[1.0]])
      batch = {input, Nx.tensor([[1.0]])}
      state = step.(batch, init.(batch, Axon.ModelState.empty()))
      expected = step.(batch, state)

      assert_not_equal(
        expected.model_state.data["dense_0"]["kernel"],
        state.model_state.data["dense_0"]["kernel"]
      )

      for target <- [:infinity, :nan] do
        skipped = step.({input, Nx.tensor([[target]])}, state)
        assert_equal(skipped.loss_scale_state.loss_scale, Nx.tensor(16_384.0))
        assert_equal(skipped.loss_scale_state.counter, Nx.tensor(0))
        assert_equal(skipped.model_state.data, state.model_state.data)
        assert Nx.to_template(skipped.optimizer_state) == Nx.to_template(state.optimizer_state)
        assert_equal(skipped.optimizer_state, state.optimizer_state)

        resumed = step.(batch, skipped)
        assert_equal(resumed.model_state.data, expected.model_state.data)
        assert Nx.to_template(resumed.optimizer_state) == Nx.to_template(expected.optimizer_state)
        assert_equal(resumed.optimizer_state, expected.optimizer_state)
      end
    end

    test "dynamic loss scaling skips the whole update if one vectorized gradient overflows" do
      initializer = fn shape, type ->
        Nx.broadcast(Nx.tensor(0, type: type), Tuple.insert_at(shape, 0, 2))
        |> Nx.vectorize(:member)
      end

      model =
        Axon.input("x", shape: {nil, 1})
        |> Axon.dense(1, use_bias: false, kernel_initializer: initializer)
        |> Axon.nx(&Nx.devectorize/1)

      # Each member's update depends on both gradients.
      update = fn grads, state, _ ->
        updates =
          Nx.Defn.Composite.traverse(grads, fn g ->
            mean = g |> Nx.devectorize(keep_names: false) |> Nx.mean(axes: [0])
            Nx.multiply(Nx.add(g, mean), -0.005)
          end)

        {updates, %{count: Nx.add(state.count, 1)}}
      end

      batch = fn target -> {Nx.tensor([[1.0]]), Nx.tensor([[[1.0]], [[target]]])} end

      # Adam's first update adds the member axis to both moment buffers.
      {init, step} = Loop.train_step(model, :mean_squared_error, :adam, loss_scale: :dynamic)
      state = init.(batch.(1.0), Axon.ModelState.empty())

      assert_raise RuntimeError, ~r/stable.*init_fn/, fn ->
        step.(batch.(:nan), state)
      end

      for optimizer <- [:sgd, {fn _ -> %{count: Nx.tensor(0)} end, update}] do
        {init, step} =
          Loop.train_step(model, :mean_squared_error, optimizer, loss_scale: :dynamic)

        state = init.(batch.(1.0), Axon.ModelState.empty())
        normal = step.(batch.(1.0), state)
        kernel = normal.model_state.data["dense_0"]["kernel"]
        assert kernel.vectorized_axes == [member: 2]
        assert_all_close(Nx.devectorize(kernel), Nx.tensor([[[0.01]], [[0.01]]]))
        template = Nx.to_template(state.optimizer_state)
        assert Nx.to_template(normal.optimizer_state) === template

        for target <- [:nan, :infinity] do
          skipped = step.(batch.(target), state)
          assert_equal(skipped.model_state.data, state.model_state.data)
          assert Nx.to_template(skipped.optimizer_state) === template
          assert_equal(skipped.optimizer_state, state.optimizer_state)
          assert Nx.to_number(skipped.loss_scale_state.loss_scale) == 16_384.0
          assert Nx.to_number(skipped.loss_scale_state.counter) == 0

          resumed = step.(batch.(1.0), skipped)
          assert_equal(resumed.model_state.data, normal.model_state.data)
          assert Nx.to_template(resumed.optimizer_state) === template
          assert_equal(resumed.optimizer_state, normal.optimizer_state)
          assert Nx.to_number(resumed.loss_scale_state.counter) == 1
        end
      end
    end

    test "dynamic loss scaling still skips an overflow at the minimum scale" do
      model = Axon.input("input", shape: {nil, 1}) |> Axon.dense(1, kernel_initializer: :zeros)
      scale = Axon.LossScale.dynamic(init_scale: 1, min_loss_scale: 1)
      {init, step} = Loop.train_step(model, :mean_squared_error, :sgd, loss_scale: scale)
      input = Nx.tensor([[1.0]])
      state = init.({input, input}, Axon.ModelState.empty())

      skipped = step.({input, Nx.tensor([[:nan]])}, state)
      assert_equal(skipped.loss_scale_state.loss_scale, Nx.tensor(1.0))
      assert_equal(skipped.model_state.data, state.model_state.data)
    end

    test "metadata in a custom loss scaler does not control optimizer updates" do
      model = Axon.input("input", shape: {nil, 2}) |> Axon.dense(1, kernel_initializer: :zeros)
      batch = {Nx.tensor([[1.0, 2.0]]), Nx.tensor([[1.0]])}

      for value <- [0, [1, 1]] do
        scaler = {
          fn -> %{gradients_finite?: Nx.tensor(value, type: :u8)} end,
          fn loss, _ -> loss end,
          fn grads, state -> {grads, state} end
        }

        {init, step} = Loop.train_step(model, :mean_squared_error, :sgd, loss_scale: scaler)
        state = step.(batch, init.(batch, Axon.ModelState.empty()))
        assert_all_close(state.model_state.data["dense_0"]["kernel"], Nx.tensor([[0.02], [0.04]]))
        assert_equal(state.loss_scale_state.gradients_finite?, Nx.tensor(value, type: :u8))
      end
    end

    test "a custom unscale can clean one gradient column without losing the other" do
      model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(2, kernel_initializer: :zeros)
      input = Nx.tensor([[1.0, 2.0]])
      {init, scale, _} = Axon.LossScale.dynamic(init_scale: 8)

      clean = fn grads, state ->
        cleaned =
          Nx.Defn.Composite.traverse(grads, fn x ->
            bad = Nx.logical_or(Nx.is_nan(x), Nx.is_infinity(x))
            Nx.select(bad, 0.0, Nx.divide(x, state.loss_scale))
          end)

        {cleaned, %{state | counter: Nx.add(state.counter, 1)}}
      end

      for scale_fn <- [scale, fn x, s -> scale.(x, s) end], optimizer <- [:sgd, :adam] do
        {start, step} =
          Loop.train_step(model, :mean_squared_error, optimizer,
            loss_scale: {init, scale_fn, clean}
          )

        batch = {input, Nx.tensor([[1.0, 0.0]])}
        state = start.(batch, Axon.ModelState.empty())
        expected = step.(batch, state)

        for target <- [:nan, :infinity] do
          result = step.({input, Nx.tensor([[1.0, target]])}, state)
          assert_equal(result.model_state.data, expected.model_state.data)
          assert_equal(result.optimizer_state, expected.optimizer_state)
          assert_equal(result.loss_scale_state.counter, Nx.tensor(1))
        end
      end
    end

    test "dynamic loss scaling allows an optimizer to initialize momentum on a finite step" do
      model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(1, kernel_initializer: :zeros)
      batch = {Nx.tensor([[1.0, 2.0]]), Nx.tensor([[1.0]])}

      update = fn grads, state, _params ->
        delta = Nx.Defn.Composite.traverse(grads, &Nx.multiply(&1, -0.01))

        v =
          case state do
            %{v: v} -> Axon.Shared.deep_merge(v, delta, &Nx.add(Nx.multiply(&1, 0.9), &2))
            %{} -> delta
          end

        {v, %{v: v}}
      end

      optimizer = {fn _ -> %{} end, update}
      loop = Loop.trainer(model, :mean_squared_error, optimizer, loss_scale: :dynamic, log: 0)
      first = Loop.run(loop, [batch], Axon.ModelState.empty()).step_state
      assert_all_close(first.model_state.data["dense_0"]["kernel"], Nx.tensor([[0.02], [0.04]]))

      assert_raise RuntimeError, ~r/stable.*init_fn/, fn ->
        Loop.run(loop, [{elem(batch, 0), Nx.tensor([[:nan]])}], Axon.ModelState.empty())
      end

      second = Loop.run(loop, [batch, batch], Axon.ModelState.empty(), strict?: false).step_state

      assert_all_close(
        second.model_state.data["dense_0"]["kernel"],
        Nx.tensor([[0.0556], [0.1112]])
      )
    end

    test "dynamic loss scaling accepts literal and captured optimizer values" do
      captured = Nx.tensor([7.0], backend: Nx.BinaryBackend)
      check_optimizer_transition(fn -> %{} end, fn -> %{step: 1, buffer: captured} end)
    end

    test "an overflow cannot combine the next optimizer phase with the previous buffer" do
      alias AxonTestUtil.PhasedOptimizer

      check_optimizer_transition(
        fn -> %PhasedOptimizer{phase: :warmup, buffer: Nx.tensor(0)} end,
        fn -> %PhasedOptimizer{phase: :steady, buffer: Nx.tensor(1)} end
      )
    end

    test "a finite update preserves changes to optimizer tensor types and axes" do
      for {before, after_step} <- [
            {fn -> Nx.tensor([0.0]) end, fn -> Nx.tensor([2.0], type: :bf16) end},
            {fn -> Nx.tensor([16_777_217], type: :s64) end, fn -> Nx.tensor([9.0]) end},
            {fn -> Nx.tensor([0], names: [:old]) end, fn -> Nx.tensor([9], names: [:new]) end},
            {fn -> Nx.vectorize(Nx.tensor([1, 2]), :batch) end, fn -> Nx.tensor(9) end}
          ] do
        check_optimizer_transition(fn -> %{v: before.()} end, fn -> %{v: after_step.()} end)
      end
    end

    defp check_optimizer_transition(before, after_step) do
      model = Axon.input("x", shape: {nil, 1}) |> Axon.dense(1, kernel_initializer: :zeros)
      input = Nx.tensor([[1.0]])
      optimizer = {fn _ -> before.() end, fn g, _, _ -> {g, after_step.()} end}
      {init, step} = Loop.train_step(model, :mean_squared_error, optimizer, loss_scale: :dynamic)
      state = init.({input, input}, Axon.ModelState.empty())
      actual = step.({input, input}, state).optimizer_state
      expected = after_step.()
      assert Nx.to_template(actual) === Nx.to_template(expected)
      assert_equal(actual, expected)

      assert_raise RuntimeError, ~r/stable.*init_fn/, fn ->
        step.({input, Nx.tensor([[:nan]])}, state)
      end
    end

    test "an overflow cannot pair different optimizer keys with the same number of tensors" do
      model = Axon.input("x", shape: {nil, 1}) |> Axon.dense(1, kernel_initializer: :zeros)
      input = Nx.tensor([[1.0]])

      optimizer =
        {fn _ -> %{before: Nx.tensor(0)} end, fn g, _, _ -> {g, %{new: Nx.tensor(9)}} end}

      {init, step} = Loop.train_step(model, :mean_squared_error, optimizer, loss_scale: :dynamic)
      state = init.({input, input}, Axon.ModelState.empty())
      assert_equal(step.({input, input}, state).optimizer_state, %{new: Nx.tensor(9)})

      assert_raise RuntimeError, ~r/initialize the full optimizer state/, fn ->
        step.({input, Nx.tensor([[:nan]])}, state)
      end
    end

    test "a dynamic loss scale checkpoint resumes with the same two state keys" do
      model = Axon.input("input", shape: {nil, 1}) |> Axon.dense(1)
      batch = {Nx.tensor([[1.0]]), Nx.tensor([[1.0]])}
      loop = Loop.trainer(model, :mean_squared_error, :adam, loss_scale: :dynamic, log: 0)
      state = Loop.run(loop, [batch], Axon.ModelState.empty())
      old = update_in(state.step_state.loss_scale_state, &Map.take(&1, [:loss_scale, :counter]))
      restored = old |> Loop.serialize_state() |> Loop.deserialize_state()
      resumed = Loop.run(Loop.from_state(loop, restored), [batch, batch], Axon.ModelState.empty())

      assert_equal(resumed.step_state.i, Nx.u64(3))
      assert map_size(resumed.step_state.loss_scale_state) == 2
    end

    @tag :exla_only
    test "dynamic loss scaling supports donation across normal and overflow batches" do
      model = Axon.input("input", shape: {nil, 1}) |> Axon.dense(1, kernel_initializer: :zeros)
      input = Nx.tensor([[1.0]])
      batch = {input, Nx.tensor([[1.0]])}
      overflow = {input, Nx.tensor([[:nan]])}

      for optimizer <- [:adam, :sgd] do
        loop = Loop.trainer(model, :mean_squared_error, optimizer, loss_scale: :dynamic, log: 0)

        run = fn data ->
          Loop.run(loop, data, Axon.ModelState.empty(), donate_state?: true).step_state
        end

        normal = run.([batch, batch])
        recovered = run.([batch, overflow, batch])
        assert_equal(recovered.model_state.data, normal.model_state.data)
        assert Nx.to_template(recovered.optimizer_state) == Nx.to_template(normal.optimizer_state)
        assert_equal(recovered.optimizer_state, normal.optimizer_state)
        assert_equal(recovered.loss_scale_state.loss_scale, Nx.tensor(16_384.0))
      end
    end

    test "train_step/3 updates stateful layers after single step" do
      val = Nx.broadcast(1, {1, 8})

      model = Axon.constant(val) |> Axon.batch_norm(name: "batch_norm")
      {init_fn, step_fn} = Axon.Loop.train_step(model, :mean_squared_error, :adam)

      state = init_fn.({val, val}, Axon.ModelState.empty())
      state = step_fn.({val, val}, state)

      assert_all_close(state.model_state.data["batch_norm"]["mean"], Nx.broadcast(0.9, {8}))
      assert_all_close(state.model_state.data["batch_norm"]["var"], Nx.broadcast(0.1, {8}))

      val = Nx.broadcast(1, {1, 1, 8})
      model = Axon.constant(val) |> Axon.instance_norm(name: "instance_norm")
      {init_fn, step_fn} = Axon.Loop.train_step(model, :mean_squared_error, :adam)

      state = init_fn.({val, val}, Axon.ModelState.empty())
      state = step_fn.({val, val}, state)

      assert_all_close(state.model_state.data["instance_norm"]["mean"], Nx.broadcast(0.9, {8}))
      assert_all_close(state.model_state.data["instance_norm"]["var"], Nx.broadcast(0.1, {8}))
    end

    test "train_step/3 applies parameter constraints after the update" do
      input = Axon.input("input", shape: {nil, 4})

      w =
        Axon.param("w", {1, 4},
          initializer: fn shape, type -> Nx.broadcast(Nx.tensor(-1.0, type: type), shape) end,
          constraint: :non_negative
        )

      model = Axon.layer(fn x, w, _opts -> Nx.multiply(x, w) end, [input, w], name: "custom")
      {init_fn, step_fn} = Axon.Loop.train_step(model, :mean_squared_error, :sgd)

      x = Nx.broadcast(1.0, {2, 4})
      y = Nx.broadcast(-2.0, {2, 4})

      state = init_fn.({x, y}, Axon.ModelState.empty())
      assert_equal(state.model_state.data["custom"]["w"], Nx.broadcast(-1.0, {1, 4}))
      assert %{"custom" => %{"w" => constraint}} = state.model_state.constraints

      state = step_fn.({x, y}, state)

      # SGD alone would keep the parameter negative
      assert_equal(state.model_state.data["custom"]["w"], Nx.broadcast(0.0, {1, 4}))
      assert %{"custom" => %{"w" => ^constraint}} = state.model_state.constraints
    end

    test "train_step/3 does not constrain frozen parameters" do
      input = Axon.input("input", shape: {nil, 4})

      w =
        Axon.param("w", {1, 4},
          initializer: fn shape, type -> Nx.broadcast(Nx.tensor(-1.0, type: type), shape) end,
          constraint: :non_negative
        )

      model = Axon.layer(fn x, w, _opts -> Nx.multiply(x, w) end, [input, w], name: "custom")
      {init_fn, step_fn} = Axon.Loop.train_step(model, :mean_squared_error, :sgd)

      x = Nx.broadcast(1.0, {2, 4})
      y = Nx.broadcast(-2.0, {2, 4})

      state = init_fn.({x, y}, Axon.ModelState.empty())
      state = %{state | model_state: Axon.ModelState.freeze(state.model_state)}
      state = step_fn.({x, y}, state)

      assert_equal(state.model_state.data["custom"]["w"], Nx.broadcast(-1.0, {1, 4}))
    end

    test "train_step/3 initializes the step state in the types the step produces" do
      model = precision_model({:f, 64})
      batch = precision_batch()

      for loss_scale <- [:identity, :dynamic, :static] do
        {init_fn, step_fn} =
          Loop.train_step(model, :mean_squared_error, :adam, loss_scale: loss_scale)

        state = init_fn.(batch, Axon.ModelState.empty())
        next = step_fn.(batch, state)

        assert Nx.type(state.loss) == {:f, 64}
        assert Nx.type(elem(state.optimizer_state, 1).mu["dense_0"]["kernel"]) == {:f, 64}
        assert Nx.type(state.model_state.data["dense_0"]["kernel"]) == {:f, 64}
        assert leaf_types(state) == leaf_types(next)
      end
    end

    test "train_step/3 keeps f32 state under an f16 policy" do
      model = precision_model({:f, 16})
      batch = precision_batch()

      {init_fn, step_fn} = Loop.train_step(model, :mean_squared_error, :adam)

      state = init_fn.(batch, Axon.ModelState.empty())
      next = step_fn.(batch, state)

      assert Nx.type(state.loss) == {:f, 32}
      assert Nx.type(elem(state.optimizer_state, 1).mu["dense_0"]["kernel"]) == {:f, 32}
      assert Nx.type(state.model_state.data["dense_0"]["kernel"]) == {:f, 16}
      assert leaf_types(state) == leaf_types(next)
    end

    test "train_step/3 allows an optimizer to create its state on the first step" do
      model = Axon.input("x", shape: {nil, 1}) |> Axon.dense(1)
      batch = {Nx.tensor([[1.0]]), Nx.tensor([[2.0]])}

      update = fn grads, state, _ -> {grads, Map.put(state, :seen, Nx.tensor(1))} end
      {init, step} = Loop.train_step(model, :mean_squared_error, {fn _ -> %{} end, update})
      state = init.(batch, Axon.ModelState.empty())

      assert state.optimizer_state == %{}
      assert_equal(step.(batch, state).optimizer_state.seen, Nx.tensor(1))
    end

    test "dynamic loss scaling skips an overflow on the first f64 step" do
      model = precision_model({:f, 64})
      {inp, tar} = precision_batch()

      {init, step} =
        Loop.train_step(model, :mean_squared_error, :adam, loss_scale: :dynamic)

      state = init.({inp, tar}, Axon.ModelState.empty())
      skipped = step.({inp, Nx.broadcast(Nx.Constants.nan(), Nx.shape(tar))}, state)

      assert_equal(skipped.model_state.data, state.model_state.data)
      assert_equal(skipped.optimizer_state, state.optimizer_state)
      assert Nx.to_number(skipped.loss_scale_state.loss_scale) == 16_384.0
    end

    test "train_step/3 updates only trainable parameters" do
      model =
        Axon.input("input")
        |> Axon.dense(3, name: "dense_0")
        |> Axon.tanh()
        |> Axon.dense(2, name: "dense_1")

      inp = Nx.iota({4, 4}, type: :f32)
      tar = Nx.iota({4, 2}, type: :f32)

      {init_fn, step_fn} = Axon.Loop.train_step(model, :mean_squared_error, :sgd)

      state = init_fn.({inp, tar}, Axon.ModelState.empty())

      frozen_model_state =
        Axon.ModelState.freeze(state.model_state, fn
          ["dense_0" | _] -> true
          _ -> false
        end)

      new_state = step_fn.({inp, tar}, %{state | model_state: frozen_model_state})

      # frozen parameters are not in the gradient, so they must come back
      # untouched from the merge
      assert_equal(
        new_state.model_state.data["dense_0"]["kernel"],
        frozen_model_state.data["dense_0"]["kernel"]
      )

      assert_equal(
        new_state.model_state.data["dense_0"]["bias"],
        frozen_model_state.data["dense_0"]["bias"]
      )

      assert_not_equal(
        new_state.model_state.data["dense_1"]["kernel"],
        frozen_model_state.data["dense_1"]["kernel"]
      )

      assert_not_equal(
        new_state.model_state.data["dense_1"]["bias"],
        frozen_model_state.data["dense_1"]["bias"]
      )

      # the model state metadata must survive the update
      assert new_state.model_state.parameters == frozen_model_state.parameters
      assert new_state.model_state.frozen_parameters == frozen_model_state.frozen_parameters
    end

    test "train_step/3 updates nested parameters" do
      block = Axon.block(&Axon.dense(&1, 4, name: "inner"), name: "block")

      model =
        Axon.input("input")
        |> block.()
        |> Axon.tanh()
        |> block.()
        |> Axon.batch_norm(name: "norm")
        |> Axon.dense(2, name: "out")

      inp = Nx.iota({4, 4}, type: :f32)
      tar = Nx.iota({4, 2}, type: :f32)

      {init_fn, step_fn} = Axon.Loop.train_step(model, :mean_squared_error, :sgd)

      state = init_fn.({inp, tar}, Axon.ModelState.empty())
      new_state = step_fn.({inp, tar}, state)

      # nested trainable parameters are updated
      assert_not_equal(
        new_state.model_state.data["block"]["inner"]["kernel"],
        state.model_state.data["block"]["inner"]["kernel"]
      )

      # state is updated alongside the nested parameters
      assert_not_equal(
        new_state.model_state.data["norm"]["mean"],
        state.model_state.data["norm"]["mean"]
      )

      assert new_state.model_state.parameters == state.model_state.parameters
      assert new_state.model_state.state == state.model_state.state
    end

    test "train_step/3 accepts an objective function" do
      model = objective_model()
      {x, y} = objective_batch()

      # Two forward passes plus a penalty read straight from the model state,
      # none of which a loss function could express
      objective = fn forward_fn, model_state, inp, tar ->
        %{prediction: y_pred} = out = forward_fn.(model_state, inp)
        %{prediction: y_pred_scaled} = forward_fn.(model_state, Nx.multiply(inp, 2))

        penalty = model_state.data["dense_1"]["kernel"] |> Nx.pow(2) |> Nx.sum()

        loss =
          Axon.Losses.mean_squared_error(tar, y_pred, reduction: :mean)
          |> Nx.add(Axon.Losses.mean_squared_error(tar, y_pred_scaled, reduction: :mean))
          |> Nx.add(Nx.multiply(1.0e-3, penalty))

        {loss, out}
      end

      {init_fn, step_fn} =
        Axon.Loop.train_step(model, objective, Polaris.Optimizers.adam(learning_rate: 0.01))

      state = init_fn.({x, y}, Axon.ModelState.empty())

      assert %{
               i: i,
               y_true: y_true,
               y_pred: y_pred,
               loss: loss,
               model_state: %Axon.ModelState{},
               optimizer_state: _,
               loss_scale_state: _
             } = state

      assert Nx.type(i) == {:u, 64}
      assert_equal(i, Nx.u64(0))
      assert Nx.shape(y_true) == {2, 1}
      assert Nx.shape(y_pred) == {2, 1}
      assert_equal(loss, Nx.tensor(0.0))

      first = step_fn.({x, y}, state)
      last = Enum.reduce(1..4, first, fn _, state -> step_fn.({x, y}, state) end)

      assert Nx.type(last.i) == {:u, 64}
      assert_equal(last.i, Nx.u64(5))
      assert Nx.shape(last.y_pred) == {2, 1}
      assert Nx.to_number(last.loss) < Nx.to_number(first.loss)
    end

    for loss_scale <- [:identity, :dynamic] do
      test "train_step/3 with an objective matches the equivalent loss with #{loss_scale} loss scale" do
        model = objective_model()
        {x, y} = objective_batch()
        loss_scale = unquote(loss_scale)

        objective = fn forward_fn, model_state, inp, tar ->
          %{prediction: y_pred} = out = forward_fn.(model_state, inp)
          {Axon.Losses.mean_squared_error(tar, y_pred, reduction: :mean), out}
        end

        {model_init_fn, _} = Axon.build(model)
        initial_state = model_init_fn.(x, Axon.ModelState.empty())

        run = fn loss ->
          {init_fn, step_fn} =
            Axon.Loop.train_step(model, loss, Polaris.Optimizers.adam(learning_rate: 0.01),
              loss_scale: loss_scale
            )

          state = init_fn.({x, y}, initial_state)
          Enum.reduce(1..3, state, fn _, state -> step_fn.({x, y}, state) end)
        end

        from_loss = run.(:mean_squared_error)
        from_objective = run.(objective)

        assert_all_close(from_objective.model_state.data, from_loss.model_state.data)
        assert_all_close(from_objective.loss, from_loss.loss)
        assert_equal(from_objective.loss_scale_state, from_loss.loss_scale_state)
      end
    end

    test "train_step/3 objective receives the training-mode forward function" do
      val = Nx.broadcast(1, {1, 8})

      model = Axon.constant(val) |> Axon.batch_norm(name: "batch_norm")

      objective = fn forward_fn, model_state, inp, tar ->
        %{prediction: y_pred} = out = forward_fn.(model_state, inp)
        {Axon.Losses.mean_squared_error(tar, y_pred, reduction: :mean), out}
      end

      {init_fn, step_fn} = Axon.Loop.train_step(model, objective, :adam)

      state = init_fn.({val, val}, Axon.ModelState.empty())
      state = step_fn.({val, val}, state)

      assert_all_close(state.model_state.data["batch_norm"]["mean"], Nx.broadcast(0.9, {8}))
      assert_all_close(state.model_state.data["batch_norm"]["var"], Nx.broadcast(0.1, {8}))
    end

    test "train_step/3 initializes metrics from the objective prediction shape" do
      model = Axon.input("input", shape: {nil, 2}) |> Axon.dense(3)
      batch = {Nx.tensor([[1.0, 2.0]]), Nx.tensor([1.0])}

      objective = fn forward, state, inputs, targets ->
        output = forward.(state, inputs)
        prediction = Nx.mean(output.prediction, axes: [1])
        loss = Axon.Losses.mean_squared_error(targets, prediction, reduction: :mean)
        {loss, %{output | prediction: prediction}}
      end

      {init, step} = Loop.train_step(model, objective, :sgd)
      state = init.(batch, Axon.ModelState.empty())
      assert_equal(state.y_pred, Nx.tensor([0.0]))
      assert Nx.shape(step.(batch, state).y_pred) == {1}
    end

    test "train_step/3 raises when an objective does not return {loss, output}" do
      model = objective_model()
      {x, y} = objective_batch()

      objective = fn forward_fn, model_state, inp, tar ->
        %{prediction: y_pred} = forward_fn.(model_state, inp)
        Axon.Losses.mean_squared_error(tar, y_pred, reduction: :mean)
      end

      {init_fn, _step_fn} = Axon.Loop.train_step(model, objective, :sgd)

      assert_raise ArgumentError, ~r/objective function must return a 2-tuple/, fn ->
        init_fn.({x, y}, Axon.ModelState.empty())
      end
    end

    test "train_step/3 leaves frozen parameters unchanged with an objective" do
      model = objective_model()
      {x, y} = objective_batch()

      objective = fn forward_fn, model_state, inp, tar ->
        %{prediction: y_pred} = out = forward_fn.(model_state, inp)
        {Axon.Losses.mean_squared_error(tar, y_pred, reduction: :mean), out}
      end

      {init_fn, step_fn} = Axon.Loop.train_step(model, objective, :sgd)
      {init_optimizer_fn, _} = Polaris.Optimizers.sgd()

      state = init_fn.({x, y}, Axon.ModelState.empty())

      model_state =
        Axon.ModelState.freeze(state.model_state, fn [layer | _] -> layer == "dense_0" end)

      optimizer_state = init_optimizer_fn.(Axon.ModelState.trainable_parameters(model_state))
      state = %{state | model_state: model_state, optimizer_state: optimizer_state}

      trained = Enum.reduce(1..2, state, fn _, state -> step_fn.({x, y}, state) end)

      assert_equal(trained.model_state.data["dense_0"], model_state.data["dense_0"])

      assert_not_equal(
        trained.model_state.data["dense_1"]["kernel"],
        model_state.data["dense_1"]["kernel"]
      )
    end
  end

  defp objective_model do
    Axon.input("input", shape: {nil, 4})
    |> Axon.dense(8, name: "dense_0")
    |> Axon.dense(1, name: "dense_1")
  end

  defp objective_batch do
    x = Nx.iota({2, 4}, type: :f32) |> Nx.divide(10)
    {x, Nx.sum(x, axes: [1], keep_axes: true)}
  end

  defp objective_data do
    for i <- 1..4 do
      x = Nx.iota({2, 4}, type: :f32) |> Nx.add(i) |> Nx.divide(10)
      {x, Nx.sum(x, axes: [1], keep_axes: true)}
    end
  end

  describe "constraints on frozen and tied parameters" do
    test "a graph-frozen weight inside a block is not projected" do
      weight = fn x ->
        w =
          Axon.param("a", {1, 1},
            constraint: :non_negative,
            initializer: fn shape, type -> Nx.broadcast(Nx.tensor(-1.0, type: type), shape) end
          )

        Axon.layer(fn x, w, _ -> Nx.multiply(x, w) end, [x, %{w | frozen: true}], name: "inner")
      end

      model = Axon.block(weight, name: "block").(Axon.input("x"))
      {init_fn, step_fn} = Loop.train_step(model, :mean_squared_error, :sgd)
      batch = {Nx.tensor([[1.0]]), Nx.tensor([[1.0]])}

      state = init_fn.(batch, Axon.ModelState.empty())
      trained = step_fn.(batch, state).model_state

      assert trained.frozen_parameters == %{"block" => %{"inner" => ["a"]}}
      assert_equal(trained.data["block"]["inner"]["a"], Nx.tensor([[-1.0]]))
    end

    test "trains a tied weight through both of its uses and constrains its source" do
      model =
        Axon.input("x")
        |> Axon.dense(2,
          name: "a",
          use_bias: false,
          kernel_initializer: fn shape, type ->
            Nx.broadcast(Nx.tensor(-1.0, type: type), shape)
          end
        )
        |> Axon.dense(2, name: "b", use_bias: false)

      {build, _} = Axon.build(model)
      x = Nx.tensor([[1.0, 1.0]])

      tied =
        build.(x, Axon.ModelState.empty())
        |> Axon.ModelState.tie(["b", "kernel"], ["a", "kernel"])

      # The gradient of the shared kernel sums to -12, -6 from each use
      for {constraint, expected} <- [{&Nx.min(&1, 0), -0.88}, {&Nx.max(&1, 0), 0.0}] do
        state = Axon.ModelState.constrain(tied, &(&1 == ["a", "kernel"]), constraint)
        {init_fn, step_fn} = Loop.train_step(model, :mean_squared_error, :sgd)
        trained = step_fn.({x, x}, init_fn.({x, x}, state)).model_state

        assert_all_close(trained.data["a"]["kernel"], Nx.broadcast(expected, {2, 2}))

        assert %Axon.ModelState.SharedParameter{path: ["a", "kernel"]} =
                 trained.data["b"]["kernel"]
      end

      # The compiled loop keeps the reference across steps
      state = Axon.ModelState.constrain(tied, &(&1 == ["a", "kernel"]), &Nx.max(&1, 0))

      ExUnit.CaptureIO.capture_io(fn ->
        trained =
          model
          |> Loop.trainer(:mean_squared_error, :adam, loss_scale: :dynamic)
          |> Loop.run([{x, x}, {x, x}], state, epochs: 2)

        assert %Axon.ModelState.SharedParameter{} =
                 trained.step_state.model_state.data["b"]["kernel"]
      end)
    end
  end

  describe "keep_gradients?" do
    defp gradients_model do
      Axon.input("input", shape: {nil, 1}) |> Axon.dense(1, name: "dense", use_bias: false)
    end

    defp gradients_batch do
      {Nx.tensor([[1.0], [2.0]]), Nx.tensor([[0.0], [0.0]])}
    end

    # Asserts every leaf of the init template has the shape and type of the
    # corresponding leaf of the step output. This is what strict compilation
    # in `Axon.Loop.run/4` requires of the step state.
    defp assert_same_template(template, output) do
      template_leaves = Nx.Defn.Composite.flatten_list([template])
      output_leaves = Nx.Defn.Composite.flatten_list([output])
      assert length(template_leaves) == length(output_leaves)

      for {leaf, expected} <- Enum.zip(template_leaves, output_leaves) do
        assert Nx.shape(leaf) == Nx.shape(expected)
        assert Nx.type(leaf) == Nx.type(expected)
      end
    end

    defp grad_norm(grads) do
      grads
      |> Nx.Defn.Composite.reduce(Nx.tensor(0.0), fn g, acc ->
        Nx.add(acc, Nx.sum(Nx.pow(g, 2)))
      end)
      |> Nx.sqrt()
    end

    test "train_step/4 does not add gradients to the step state by default" do
      model = gradients_model()
      batch = gradients_batch()

      {init_fn, step_fn} = Axon.Loop.train_step(model, :mean_squared_error, :sgd)

      state = init_fn.(batch, Axon.ModelState.empty())
      refute Map.has_key?(state, :gradients)

      state = step_fn.(batch, state)
      refute Map.has_key?(state, :gradients)
    end

    for {before_resume, after_resume} <- [
          {false, true},
          {true, false},
          {true, true},
          {false, false}
        ] do
      test "resumes a checkpoint with keep_gradients? from #{before_resume} to #{after_resume}" do
        model =
          Axon.input("input")
          |> Axon.dense(1, name: "dense", use_bias: false, kernel_initializer: :ones)

        trainer = fn keep? ->
          Loop.trainer(model, :mean_squared_error, Polaris.Optimizers.sgd(learning_rate: 0.1),
            keep_gradients?: keep?,
            log: 0
          )
        end

        batch = gradients_batch()

        checkpoint =
          trainer.(unquote(before_resume))
          |> Loop.run([batch])
          |> Loop.serialize_state()
          |> Loop.deserialize_state()

        # Two batches exercise reuse of the strictly compiled step.
        result =
          trainer.(unquote(after_resume))
          |> Loop.from_state(checkpoint)
          |> Loop.handle_event(:started, fn state ->
            if unquote(after_resume) do
              expected =
                if unquote(before_resume) do
                  5.0
                else
                  0.0
                end

              assert_all_close(
                state.step_state.gradients["dense"]["kernel"],
                Nx.tensor([[expected]])
              )
            else
              refute Map.has_key?(state.step_state, :gradients)
            end

            {:continue, state}
          end)
          |> Loop.run([batch, batch])

        state = result.step_state
        assert Nx.type(state.i) == {:u, 64}
        assert_equal(state.i, Nx.u64(3))
        assert_all_close(state.model_state.data["dense"]["kernel"], Nx.tensor([[0.125]]))

        if unquote(after_resume) do
          assert_all_close(state.gradients["dense"]["kernel"], Nx.tensor([[1.25]]))
        else
          refute Map.has_key?(state, :gradients)
        end
      end
    end

    test "resuming with gradients infers the backward pass type for mixed precision" do
      policy =
        Axon.MixedPrecision.create_policy(
          params: {:bf, 16},
          compute: {:bf, 16},
          output: {:bf, 16}
        )

      model = Axon.MixedPrecision.apply_policy(gradients_model(), policy)
      {x, y} = gradients_batch()
      batch = {Nx.as_type(x, :bf16), Nx.as_type(y, :bf16)}

      checkpoint =
        model
        |> Loop.trainer(:mean_squared_error, :sgd, loss_scale: :static, log: 0)
        |> Loop.run([batch])

      result =
        model
        |> Loop.trainer(:mean_squared_error, :sgd,
          loss_scale: :static,
          keep_gradients?: true,
          log: 0
        )
        |> Loop.from_state(checkpoint)
        |> Loop.run([batch, batch])

      assert Nx.type(result.step_state.model_state.data["dense"]["kernel"]) == {:bf, 16}
      assert Nx.type(result.step_state.gradients["dense"]["kernel"]) == {:f, 32}
    end

    test "train_step/4 returns the gradients the optimizer received" do
      model = gradients_model()
      {x, y} = batch = gradients_batch()

      {init_fn, step_fn} =
        Axon.Loop.train_step(
          model,
          :mean_squared_error,
          Polaris.Optimizers.sgd(learning_rate: 0.1),
          keep_gradients?: true
        )

      state = init_fn.(batch, Axon.ModelState.empty())
      kernel = state.model_state.data["dense"]["kernel"]

      assert %{"dense" => %{"kernel" => init_grad}} = state.gradients
      assert map_size(state.gradients) == 1
      assert_equal(init_grad, Nx.broadcast(0.0, {1, 1}))
      assert Nx.shape(init_grad) == Nx.shape(kernel)
      assert Nx.type(init_grad) == Nx.type(kernel)

      new_state = step_fn.(batch, state)
      new_kernel = new_state.model_state.data["dense"]["kernel"]

      assert %{"dense" => %{"kernel" => grad}} = new_state.gradients
      assert map_size(new_state.gradients) == 1

      # loss = mean((w * x)^2) with x = [1, 2] is 2.5 * w^2, so the gradient
      # is 5 * w, and plain SGD applies w - lr * grad.
      assert_all_close(grad, Nx.multiply(kernel, 5.0))
      assert_all_close(grad, Nx.divide(Nx.subtract(kernel, new_kernel), 0.1))
      assert_equal(new_state.y_true, y)
      assert_equal(Nx.shape(new_state.y_pred), Nx.shape(x))

      assert_same_template(state.gradients, new_state.gradients)
    end

    test "train_step/4 keeps gradients only for trainable parameters" do
      model =
        Axon.input("input", shape: {nil, 1})
        |> Axon.dense(2, name: "dense_0")
        |> Axon.dense(1, name: "dense_1")

      batch = gradients_batch()

      # Freeze from within the model's init so the frozen parameters reach
      # the step through the model state it initializes.
      {model_init_fn, model_apply_fn} = Axon.build(model, mode: :train)

      frozen_init_fn = fn inp, init_state ->
        model_init_fn.(inp, init_state)
        |> Axon.ModelState.freeze(fn [layer | _] -> layer == "dense_0" end)
      end

      {init_fn, step_fn} =
        Axon.Loop.train_step({frozen_init_fn, model_apply_fn}, :mean_squared_error, :sgd,
          keep_gradients?: true
        )

      state = init_fn.(batch, Axon.ModelState.empty())
      assert Map.keys(state.gradients) == ["dense_1"]
      assert Map.keys(state.gradients["dense_1"]) == ["bias", "kernel"]

      new_state = step_fn.(batch, state)
      assert Map.keys(new_state.gradients) == ["dense_1"]
      assert Map.keys(new_state.gradients["dense_1"]) == ["bias", "kernel"]

      assert_same_template(state.gradients, new_state.gradients)
      assert_equal(new_state.model_state.data["dense_0"], state.model_state.data["dense_0"])
    end

    test "train_step/4 keeps unscaled gradients under loss scaling" do
      model = gradients_model()
      {x, _} = batch = gradients_batch()

      {model_init_fn, _} = Axon.build(model)
      model_state = model_init_fn.(x, Axon.ModelState.empty())

      run = fn loss_scale ->
        {init_fn, step_fn} =
          Axon.Loop.train_step(model, :mean_squared_error, :sgd,
            keep_gradients?: true,
            loss_scale: loss_scale
          )

        state = init_fn.(batch, Nx.backend_copy(model_state))
        new_state = step_fn.(batch, state)
        assert_same_template(state.gradients, new_state.gradients)
        new_state.gradients
      end

      assert_all_close(run.(:identity), run.(:static))
      assert_all_close(run.(:identity), run.(:dynamic))
    end

    test "train_step/4 init template matches the gradient type under mixed precision" do
      # The backward pass can yield f32 gradients for bf16 parameters, so the
      # template cannot simply be zeros of the parameter type.
      policy =
        Axon.MixedPrecision.create_policy(
          params: {:bf, 16},
          compute: {:bf, 16},
          output: {:bf, 16}
        )

      model = Axon.MixedPrecision.apply_policy(gradients_model(), policy)
      {x, y} = gradients_batch()
      batch = {Nx.as_type(x, :bf16), Nx.as_type(y, :bf16)}

      for loss_scale <- [:identity, :static, :dynamic] do
        {init_fn, step_fn} =
          Axon.Loop.train_step(model, :mean_squared_error, :sgd,
            keep_gradients?: true,
            loss_scale: loss_scale
          )

        state = init_fn.(batch, Axon.ModelState.empty())
        assert Nx.type(state.model_state.data["dense"]["kernel"]) == {:bf, 16}

        new_state = step_fn.(batch, state)
        assert_same_template(state.gradients, new_state.gradients)
      end
    end

    test "trainer/4 exposes gradients to metrics and handlers" do
      model = gradients_model()
      data = List.duplicate(gradients_batch(), 4)

      ExUnit.CaptureIO.capture_io(fn ->
        result =
          model
          |> Axon.Loop.trainer(:mean_squared_error, :sgd, keep_gradients?: true, log: 0)
          |> Axon.Loop.metric(&grad_norm/1, "gradient norm", :running_average, [:gradients])
          |> Axon.Loop.handle_event(:iteration_completed, fn state ->
            send(self(), {:gradients, state.step_state.gradients})
            {:continue, state}
          end)
          |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 1)

        send(self(), {:result, result})
      end)

      assert_receive {:gradients, %{"dense" => %{"kernel" => _}}}
      assert_receive {:result, %State{} = result}

      assert %{"dense" => %{"kernel" => grad}} = result.step_state.gradients
      assert Nx.shape(grad) == {1, 1}
      assert Nx.to_number(result.metrics[0]["gradient norm"]) > 0
    end

    test "trainer/4 with keep_gradients? works with donate_state?: true" do
      # With w = 1 and gradient 5w, both momentum steps are exact in f32.
      # This keeps backend rounding differences out of the donation check.
      model =
        Axon.input("input")
        |> Axon.dense(1, name: "dense", use_bias: false, kernel_initializer: :ones)

      optimizer = Polaris.Optimizers.sgd(learning_rate: 0.125, momentum: 0.5)
      loop = Loop.trainer(model, :mean_squared_error, optimizer, keep_gradients?: true, log: 0)
      batch = gradients_batch()

      for donate? <- [false, true] do
        result = Loop.run(loop, [batch, batch], Axon.ModelState.empty(), donate_state?: donate?)
        state = result.step_state

        # First step gives w = 3/8. The second gradient is 15/8 and the
        # momentum update gives w = 3/8 - (5/2 + 15/8) / 8 = -11/64.
        assert_equal(state.gradients["dense"]["kernel"], Nx.tensor([[1.875]]))
        assert_equal(state.model_state.data["dense"]["kernel"], Nx.tensor([[-0.171875]]))
        assert map_leaves(state, &Nx.donatable?/1) |> Enum.uniq() == [false]
      end
    end
  end

  describe "metrics" do
    test "a metric named x computes its value instead of returning batch inputs" do
      model = Axon.input("input")
      data = [{Nx.tensor([[1.0]]), Nx.tensor([[3.0]])}]

      state =
        model
        |> Loop.trainer(:mean_squared_error, :sgd, log: 0)
        |> Loop.metric(:mean_absolute_error, "x")
        |> Loop.run(data, Axon.ModelState.empty())

      assert_equal(state.metrics[0]["x"], Nx.tensor(2.0))
    end

    test "uses default names with out of the box metrics" do
      step_fn = fn _, _ -> 1 end

      loop =
        step_fn
        |> Loop.loop()
        |> Loop.metric(:accuracy)

      %Loop{metrics: metrics} = loop

      assert Map.has_key?(metrics, "accuracy")
    end

    test "raises when no name provided for custom metric" do
      step_fn = fn _, _ -> 1 end

      assert_raise ArgumentError, ~r/must provide/, fn ->
        step_fn
        |> Loop.loop()
        |> Loop.metric(&Axon.Metrics.accuracy/2)
      end
    end

    test "warns on duplicate metrics" do
      step_fn = fn _, _ -> 1 end

      assert capture_log(fn ->
               step_fn
               |> Axon.Loop.loop()
               |> Axon.Loop.metric(:accuracy)
               |> Axon.Loop.metric(:accuracy)
             end) =~ "Metric accuracy declared twice in loop."
    end

    test "computes running average by default with supervised transform" do
      step_fn = fn _, _ -> 1 end

      loop =
        step_fn
        |> Loop.loop()
        |> Loop.metric(:accuracy)

      assert %Loop{metrics: %{"accuracy" => {avg_acc_fun, _}}} = loop

      # Torchx cannot compute u64-output sum, so we need to force a signed type
      output = %{
        foo: 1,
        y_true: Nx.tensor([[1, 0, 1]]),
        y_pred: Nx.tensor([[0.8, 0.2, 0.8]])
      }

      cur_avg_acc = 0.5
      i = 1

      assert_equal(avg_acc_fun.(cur_avg_acc, List.wrap(output), i), Nx.tensor(0.75))
    end

    test "computes a running sum with custom transform" do
      step_fn = fn _, _ -> 1 end

      loop =
        step_fn
        |> Loop.loop()
        |> Loop.metric(:true_positives, "tp", :running_sum, &Tuple.to_list/1)

      assert %Loop{metrics: %{"tp" => {sum_tp_fun, _}}} = loop

      # the type for torchx needs to be signed because u64 is not supported there
      type =
        if Nx.default_backend() == Torchx.Backend do
          {:s, 8}
        end

      output = {Nx.tensor([1, 0, 1], type: type), Nx.tensor([0, 1, 1], type: type)}
      cur_sum = 25
      i = 10

      assert_equal(sum_tp_fun.(cur_sum, List.wrap(output), i), Nx.tensor(26))
    end
  end

  # A dense model with every parameter, computation and output in `type`.
  defp precision_model(type) do
    policy = Axon.MixedPrecision.create_policy(params: type, compute: type, output: type)

    Axon.input("input", shape: {nil, 4})
    |> Axon.dense(8, activation: :relu)
    |> Axon.dense(1)
    |> Axon.MixedPrecision.apply_policy(policy)
  end

  defp precision_batch(target_type \\ {:f, 32}) do
    {Nx.iota({2, 4}, type: :f32), Nx.tensor([[1.0], [0.0]], type: target_type)}
  end

  defp leaf_types(container) do
    container
    |> List.wrap()
    |> Nx.Defn.Composite.flatten_list()
    |> Enum.map(&Nx.type/1)
  end

  describe "step state types" do
    test "runs a strict loop with an f64 mixed precision policy" do
      model = precision_model({:f, 64})
      data = List.duplicate(precision_batch(), 3)

      ExUnit.CaptureIO.capture_io(fn ->
        state =
          model
          |> Loop.trainer(:mean_squared_error, :adam)
          |> Loop.metric(:mean_absolute_error)
          |> Loop.metric(
            &Axon.Metrics.mean_absolute_error/2,
            "transformed_error",
            :running_average,
            &[&1.y_true, &1.y_pred]
          )
          |> Loop.run(data, Axon.ModelState.empty(), epochs: 2)

        assert %State{epoch: 2, metrics: metrics, step_state: step_state} = state
        assert Nx.type(step_state.loss) == {:f, 64}
        assert Nx.type(step_state.model_state.data["dense_0"]["kernel"]) == {:f, 64}
        assert Nx.type(metrics[1]["loss"]) == {:f, 64}
        assert Nx.type(metrics[1]["mean_absolute_error"]) == {:f, 64}
        assert Nx.type(metrics[1]["transformed_error"]) == {:f, 64}
      end)
    end

    test "runs a strict loop with f64 targets and an f32 model" do
      model = Axon.input("input", shape: {nil, 4}) |> Axon.dense(8) |> Axon.dense(1)
      data = List.duplicate(precision_batch({:f, 64}), 3)

      for optimizer <- [:sgd, :adam] do
        ExUnit.CaptureIO.capture_io(fn ->
          state =
            model
            |> Loop.trainer(:mean_squared_error, optimizer)
            |> Loop.run(data, Axon.ModelState.empty(), epochs: 1)

          assert %State{epoch: 1, metrics: metrics, step_state: step_state} = state
          assert Nx.type(step_state.loss) == {:f, 64}
          assert Nx.type(step_state.model_state.data["dense_0"]["kernel"]) == {:f, 32}
          assert Nx.type(metrics[0]["loss"]) == {:f, 64}
        end)
      end
    end

    test "accumulates a metric on a field first set by the step without a fixed template" do
      step = fn x, state -> Map.put(state, :out, x) end

      for opts <- [[strict?: false], [jit_compile?: false]] do
        state =
          step
          |> Loop.loop(fn _, _ -> %{} end)
          |> Loop.metric(&Nx.sum/1, "sum", :running_sum, [:out])
          |> Loop.run([Nx.tensor([1.0]), Nx.tensor([2.0])], %{}, opts)

        assert_equal(state.metrics[0]["sum"], Nx.tensor(3.0))
      end
    end
  end

  describe "looping" do
    test "runs a single strict batch with a metric on a field first set by the step" do
      step = fn x, state -> Map.put(state, :out, x) end

      for transform <- [[:out], fn state -> [state[:out]] end] do
        state =
          step
          |> Loop.loop(fn _, _ -> %{} end)
          |> Loop.metric(&Nx.sum/1, "sum", :running_sum, transform)
          |> Loop.run([Nx.tensor([1.0, 2.0])])

        assert_equal(state.metrics[0]["sum"], Nx.tensor(3.0))
      end
    end

    test "runs a single strict batch with any transform reading a field the step creates" do
      step = fn x, state -> Map.put(state, :out, x) end

      transforms = [
        fn state -> [state.out] end,
        fn state -> [Map.fetch!(state, :out)] end,
        fn %{out: out} -> [out] end,
        fn state -> [Nx.multiply(state[:out], 1)] end
      ]

      for transform <- transforms, init <- [%{}, %{seen: 0}] do
        state =
          step
          |> Loop.loop(fn _, _ -> init end)
          |> Loop.metric(&Nx.sum/1, "sum", :running_sum, transform)
          |> Loop.run([Nx.tensor([1.0, 2.0], type: :f64)])

        assert_equal(state.metrics[0]["sum"], Nx.tensor(3.0, type: :f64))
        assert Nx.type(state.metrics[0]["sum"]) == {:f, 64}
      end
    end

    test "keeps metric types across strict epochs when a handler adds a field the step reads" do
      step = fn x, state -> %{state | total: Nx.add(state.total, Nx.multiply(x, state.scale))} end

      add_scale = fn state ->
        {:continue, put_in(state.step_state[:scale], Nx.tensor(1.0, type: :f64))}
      end

      state =
        step
        |> Loop.loop(fn _, _ -> %{total: Nx.tensor(0.0, type: :f64)} end)
        |> Loop.metric(&Nx.sum/1, "sum", :running_sum, fn state -> [state.total] end)
        |> Loop.handle_event(:started, add_scale)
        |> Loop.run([Nx.tensor(1.0), Nx.tensor(1.0)], %{}, epochs: 2)

      assert_equal(state.metrics[1]["sum"], Nx.tensor(7.0, type: :f64))
      assert Nx.type(state.metrics[1]["sum"]) == {:f, 64}
    end

    test "raises the transform's own error in a strict loop" do
      step = fn x, state -> Map.put(state, :out, x) end

      loop =
        step
        |> Loop.loop(fn _, _ -> %{} end)
        |> Loop.metric(&Nx.sum/1, "sum", :running_sum, fn state -> [state.nope] end)

      assert_raise KeyError, ~r/key :nope not found/, fn -> Loop.run(loop, [Nx.tensor(1.0)]) end
    end

    test "returns initial state with epochs 0" do
      step_fn = fn _, _ -> 1 end

      state =
        step_fn
        |> Loop.loop()
        |> Loop.run([Nx.tensor(1)], %{}, epochs: 0)

      assert %State{epoch: 0, iteration: 0, times: %{}, metrics: %{}, step_state: pstate} = state

      assert pstate == %{}
    end

    test "propagates user-defined numerical data inside step_state" do
      Axon.input("input", shape: {nil, 1})
      |> Axon.dense(1)
      |> Loop.trainer(:binary_cross_entropy, :sgd, log: 0)
      |> Loop.handle_event(
        :epoch_completed,
        fn %State{step_state: pstate} = state ->
          {
            :continue,
            %State{
              state
              | step_state:
                  case pstate[:counter] do
                    nil -> Map.put(pstate, :counter, 0)
                    counter -> %{pstate | counter: Nx.to_number(counter) + 1}
                  end
            }
          }
        end
      )
      |> Loop.handle_event(
        :completed,
        fn %State{step_state: %{counter: counter}} = state ->
          assert 4 = counter

          {:continue, state}
        end
      )
      |> Loop.run(
        [{Nx.tensor([[1.0]]), Nx.tensor([[1.0]])}],
        Axon.ModelState.empty(),
        epochs: 5,
        strict?: false
      )
    end

    test "propagates user-defined numerical data inside step_state when it is nested into a tuple" do
      Axon.input("input", shape: {nil, 1})
      |> Axon.dense(1)
      |> Loop.trainer(:binary_cross_entropy, :sgd, log: 0)
      |> Loop.handle_event(
        :epoch_completed,
        fn %State{step_state: pstate} = state ->
          {
            :continue,
            %State{
              state
              | step_state:
                  case pstate[:counter] do
                    nil ->
                      Map.put(pstate, :counter, {{0}, 0})

                    {{counter}, _} ->
                      next_counter_value = Nx.to_number(counter) + 1
                      %{pstate | counter: {{next_counter_value}, next_counter_value}}
                  end
            }
          }
        end
      )
      |> Loop.handle_event(
        :completed,
        fn %State{step_state: %{counter: counter}} = state ->
          assert {{4}, 4} = counter

          {:continue, state}
        end
      )
      |> Loop.run(
        [{Nx.tensor([[1.0]]), Nx.tensor([[1.0]])}],
        Axon.ModelState.empty(),
        epochs: 5,
        strict?: false
      )
    end

    test "raises a clear error when a batch changes shape under strict compilation" do
      data = [
        {Nx.iota({8, 4}, type: :f32), Nx.iota({8, 3}, type: :f32)},
        {Nx.iota({4, 4}, type: :f32), Nx.iota({4, 3}, type: :f32)}
      ]

      message =
        assert_raise ArgumentError,
                     ~r/batch 1 of epoch 0 does not have the same shape and type/,
                     fn ->
                       Axon.input("input", shape: {nil, 4})
                       |> Axon.dense(3)
                       |> Loop.trainer(:mean_squared_error, :sgd, log: 0)
                       |> Loop.run(data, Axon.ModelState.empty())
                     end

      assert message.message =~ "f32[8][4]"
      assert message.message =~ "f32[4][4]"
      assert message.message =~ "strict?: false"
    end

    test "raises a clear error when a batch changes type under strict compilation" do
      data = [
        {Nx.iota({8, 4}, type: :f32), Nx.iota({8, 3}, type: :f32)},
        {Nx.iota({8, 4}), Nx.iota({8, 3}, type: :f32)}
      ]

      assert_raise ArgumentError,
                   ~r/batch 1 of epoch 0 does not have the same shape and type/,
                   fn ->
                     Axon.input("input", shape: {nil, 4})
                     |> Axon.dense(3)
                     |> Loop.trainer(:mean_squared_error, :sgd, log: 0)
                     |> Loop.run(data, Axon.ModelState.empty())
                   end
    end

    test "raises a clear error when a batch changes shape in an evaluation loop" do
      data = [
        {Nx.iota({8, 4}, type: :f32), Nx.iota({8, 3}, type: :f32)},
        {Nx.iota({4, 4}, type: :f32), Nx.iota({4, 3}, type: :f32)}
      ]

      model = Axon.input("input", shape: {nil, 4}) |> Axon.dense(3)
      {init_fn, _} = Axon.build(model)
      model_state = init_fn.(Nx.template({8, 4}, :f32), Axon.ModelState.empty())

      assert_raise ArgumentError,
                   ~r/batch 1 of epoch 0 does not have the same shape and type/,
                   fn ->
                     model
                     |> Loop.evaluator()
                     |> Loop.metric(:mean_absolute_error)
                     |> Loop.run(data, model_state)
                   end
    end

    test "recompiles for new batch shapes with strict?: false" do
      data = [
        {Nx.iota({8, 4}, type: :f32), Nx.iota({8, 3}, type: :f32)},
        {Nx.iota({4, 4}, type: :f32), Nx.iota({4, 3}, type: :f32)}
      ]

      assert %State{epoch: 1, event_counts: %{iteration_completed: %{total: 2}}} =
               Axon.input("input", shape: {nil, 4})
               |> Axon.dense(3)
               |> Loop.trainer(:mean_squared_error, :sgd, log: 0)
               |> Loop.run(data, Axon.ModelState.empty(), strict?: false)
    end
  end

  describe "constraints" do
    test "run/4 applies constraints attached to the initial model state" do
      model = Axon.input("input", shape: {nil, 4}) |> Axon.dense(8, name: "dense_0")
      {init_fn, _} = Axon.build(model)
      constraint = Axon.Constraints.max_norm(max: 0.1)

      model_state =
        init_fn.(Nx.template({1, 4}, :f32), Axon.ModelState.empty())
        |> Axon.ModelState.constrain(&match?(["dense_0", "kernel"], &1), constraint)

      data = [{Nx.broadcast(1.0, {2, 4}), Nx.broadcast(5.0, {2, 8})}]

      %State{step_state: %{model_state: trained}} =
        model
        |> Axon.Loop.trainer(:mean_squared_error, :sgd, log: 0)
        |> Axon.Loop.run(data, model_state, epochs: 1)

      kernel = trained.data["dense_0"]["kernel"]
      column_norms = Nx.sqrt(Nx.sum(Nx.multiply(kernel, kernel), axes: [0]))
      assert Nx.to_number(Nx.all(Nx.less_equal(column_norms, 0.1 + 1.0e-5))) == 1
      assert %{"dense_0" => %{"kernel" => ^constraint}} = trained.constraints
    end
  end

  describe "constraints with train steps" do
    test "training accepts a partially frozen LSTM, with and without constraints" do
      {model, _} = Axon.input("x", shape: {nil, 4, 3}) |> Axon.lstm(2, name: "lstm")
      {init_fn, _} = Axon.build(model)
      batch = {Nx.broadcast(1.0, {1, 4, 3}), Nx.broadcast(0.0, {1, 4, 2})}
      initial = init_fn.(elem(batch, 0), Axon.ModelState.empty())
      frozen = Axon.ModelState.freeze(initial, &(&1 == ["lstm", "bias", "bf"]))

      constrained =
        Axon.ModelState.constrain(
          frozen,
          &match?(["lstm", "bias", _], &1),
          &Nx.broadcast(7.0, Nx.shape(&1))
        )

      {init, step} = Loop.train_step(model, :mean_squared_error, :sgd)

      for state <- [frozen, constrained] do
        trained = step.(batch, init.(batch, state)).model_state
        assert_equal(trained.data["lstm"]["bias"]["bf"], initial.data["lstm"]["bias"]["bf"])
      end

      trained = step.(batch, init.(batch, constrained)).model_state

      for gate <- ["bi", "bg", "bo"] do
        assert_equal(trained.data["lstm"]["bias"][gate], Nx.broadcast(7.0, {2}))
      end
    end

    test "constraints run once per successful step and not on skipped updates" do
      model =
        Axon.input("x")
        |> Axon.dense(1, name: "d", use_bias: false, kernel_initializer: :ones)

      {init_fn, _} = Axon.build(model)
      x = Nx.tensor([[1.0]])

      start =
        init_fn.(x, Axon.ModelState.empty())
        |> Axon.ModelState.constrain(fn _ -> true end, &Nx.add(&1, 1))

      objective = fn forward, model_state, input, target ->
        output = forward.(model_state, input)
        {Axon.Losses.mean_squared_error(target, output.prediction, reduction: :mean), output}
      end

      for loss <- [:mean_squared_error, objective] do
        {init, step} = Loop.train_step(model, loss, :sgd, loss_scale: :dynamic)
        state = init.({x, x}, start)
        assert_equal(state.model_state.data["d"]["kernel"], x)

        state = step.({x, x}, state)
        assert_equal(state.model_state.data["d"]["kernel"], Nx.tensor([[2.0]]))

        skipped = step.({x, Nx.tensor([[:nan]])}, state)
        assert_equal(skipped.model_state.data, state.model_state.data)

        state = step.({x, Nx.tensor([[2.0]])}, skipped)
        assert_equal(state.model_state.data["d"]["kernel"], Nx.tensor([[3.0]]))
      end
    end

    test "a strict run keeps the parameter type when a constraint returns a wider one" do
      model = Axon.input("x") |> Axon.dense(1, name: "d", use_bias: false)
      {init_fn, _} = Axon.build(model)
      x = Nx.tensor([[1.0]])

      model_state =
        init_fn.(x, Axon.ModelState.empty())
        |> Axon.ModelState.constrain(fn _ -> true end, &Nx.as_type(&1, :f64))

      state =
        model
        |> Loop.trainer(:mean_squared_error, :adam, loss_scale: :dynamic, log: 0)
        |> Loop.run([{x, x}, {x, x}], model_state)

      assert Nx.type(state.step_state.model_state.data["d"]["kernel"]) == {:f, 32}
    end

    test "constraints of layers inside blocks are applied" do
      block =
        Axon.block(fn x ->
          w =
            Axon.param("w", {1, 1},
              constraint: :non_negative,
              initializer: fn shape, type ->
                Nx.broadcast(Nx.tensor(-1.0, type: type), shape)
              end
            )

          Axon.layer(fn x, w, _ -> Nx.multiply(x, w) end, [x, w], name: "inner")
        end)

      {init, step} =
        Loop.train_step(block.(Axon.input("x")), :mean_squared_error, :sgd)

      batch = {Nx.tensor([[1.0]]), Nx.tensor([[-1.0]])}
      state = step.(batch, init.(batch, Axon.ModelState.empty()))

      assert_equal(state.model_state.data["block_0"]["inner"]["w"], Nx.tensor([[0.0]]))
    end
  end

  describe "streaming" do
    defp counting_loop do
      Loop.loop(fn _, state -> Nx.add(state, 1) end)
    end

    test "emits the accumulated state at the end of every epoch" do
      states =
        counting_loop()
        |> Loop.stream([Nx.tensor(1), Nx.tensor(1)], Nx.tensor(0), epochs: 3)
        |> Enum.to_list()

      assert [%State{} = s0, %State{} = s1, %State{} = s2] = states

      assert [0, 1, 2] == Enum.map(states, & &1.epoch)
      # each epoch runs two iterations
      assert [2, 2, 2] == Enum.map(states, & &1.iteration)

      assert_equal(s0.step_state, Nx.tensor(2))
      assert_equal(s1.step_state, Nx.tensor(4))
      assert_equal(s2.step_state, Nx.tensor(6))

      assert [0] == Map.keys(s0.times)
      assert [2] == Map.keys(s2.times)
    end

    test "emits nothing with epochs 0" do
      assert [] ==
               counting_loop()
               |> Loop.stream([Nx.tensor(1)], Nx.tensor(0), epochs: 0)
               |> Enum.to_list()
    end

    test "runs indefinitely without epochs, bounded only by the consumer" do
      stream = Loop.stream(counting_loop(), [Nx.tensor(1)], Nx.tensor(0))

      assert [0, 1, 2, 3, 4] == stream |> Enum.take(5) |> Enum.map(& &1.epoch)

      # the same stream can be driven for as many epochs as are demanded
      assert 25 ==
               stream
               |> Stream.drop(24)
               |> Enum.at(0)
               |> Map.fetch!(:step_state)
               |> Nx.to_number()

      # and can be bounded by state instead of by count
      last =
        stream
        |> Enum.reduce_while(nil, fn state, _ ->
          if Nx.to_number(state.step_state) < 7 do
            {:cont, state}
          else
            {:halt, state}
          end
        end)

      assert 7 == Nx.to_number(last.step_state)
    end

    test "is lazy and only runs the epochs which are demanded" do
      {:ok, agent} = Agent.start_link(fn -> 0 end)

      data =
        Stream.map([Nx.tensor(1)], fn batch ->
          Agent.update(agent, &(&1 + 1))
          batch
        end)

      stream = Loop.stream(counting_loop(), data, Nx.tensor(0))

      # building the stream does not init or run anything
      assert 0 == Agent.get(agent, & &1)

      assert [%State{}, %State{}] = Enum.take(stream, 2)

      # one batch for the sample data used to init, plus one per demanded epoch
      assert 3 == Agent.get(agent, & &1)
    end

    test "is re-enumerable" do
      stream = Loop.stream(counting_loop(), [Nx.tensor(1)], Nx.tensor(0), epochs: 2)

      first = Enum.map(Enum.to_list(stream), & &1.step_state)
      second = Enum.map(Enum.to_list(stream), & &1.step_state)

      assert [_, _] = first

      for {run, rerun, expected} <- Enum.zip([first, second, [Nx.tensor(1), Nx.tensor(2)]]) do
        assert_equal(run, expected)
        assert_equal(rerun, expected)
      end
    end

    test "ends an unbounded stream when a handler halts the loop" do
      states =
        counting_loop()
        |> Loop.handle_event(:epoch_completed, fn %State{epoch: epoch} = state ->
          if epoch == 1 do
            {:halt_loop, state}
          else
            {:continue, state}
          end
        end)
        |> Loop.stream([Nx.tensor(1)], Nx.tensor(0))
        |> Enum.to_list()

      assert [%State{epoch: 0}, %State{epoch: 1, status: :halted}] = states
    end

    test "does not emit epochs which were halted" do
      {:ok, agent} = Agent.start_link(fn -> 0 end)

      states =
        counting_loop()
        |> Loop.handle_event(:epoch_started, fn state ->
          case Agent.get_and_update(agent, &{&1, &1 + 1}) do
            0 -> {:halt_epoch, state}
            _ -> {:continue, state}
          end
        end)
        |> Loop.stream([Nx.tensor(1)], Nx.tensor(0), epochs: 3)
        |> Enum.to_list()

      assert [%State{}, %State{}] = states
    end

    test "emits per-epoch metrics" do
      states =
        counting_loop()
        |> Loop.metric(& &1, "count", :running_average, &[&1])
        |> Loop.stream([Nx.tensor(1), Nx.tensor(1)], Nx.tensor(0), epochs: 2)
        |> Enum.to_list()

      # metrics are per-epoch, not the epoch => metrics map returned by run/4
      assert [%State{metrics: first}, %State{metrics: second}] = states
      assert_equal(first["count"], Nx.tensor(1.5))
      assert_equal(second["count"], Nx.tensor(3.5))
    end

    test "run/4 matches the final state of the stream" do
      model = Axon.input("input", shape: {nil, 1}) |> Axon.dense(1)
      data = [{Nx.tensor([[1.0]]), Nx.tensor([[1.0]])}]
      loop = Loop.trainer(model, :mean_squared_error, :sgd, log: 0, seed: 0)

      %State{step_state: %{model_state: model_state}} =
        Loop.run(loop, data, Axon.ModelState.empty(), epochs: 3)

      states =
        loop
        |> Loop.stream(data, Axon.ModelState.empty(), epochs: 3)
        |> Enum.to_list()

      assert [_, _, %State{step_state: %{model_state: last_model_state}}] = states
      assert_equal(model_state, last_model_state)
    end
  end

  describe "trainer" do
    test "returns clear error on bad inputs" do
      model = Axon.input("input")
      data = Stream.repeatedly(fn -> Nx.tensor(5) end)

      assert_raise ArgumentError, ~r/invalid arguments/, fn ->
        model
        |> Axon.Loop.trainer(:categorical_cross_entropy, :adam)
        |> Axon.Loop.run(data, %{})
      end
    end

    test "raises when a batch does not match the declared input shape" do
      data = [{Nx.iota({8, 4}, type: :f32), Nx.iota({8, 3}, type: :f32)}]

      assert_raise ArgumentError, ~r/invalid input "input".*Dimension 1 is 4, expected 8/, fn ->
        Axon.input("input", shape: {nil, 8})
        |> Axon.dense(3)
        |> Loop.trainer(:mean_squared_error, :sgd, log: 0)
        |> Loop.run(data, Axon.ModelState.empty())
      end
    end

    test "validate_inputs: false treats the declared input shape as a hint" do
      data = [{Nx.iota({8, 4}, type: :f32), Nx.iota({8, 3}, type: :f32)}]

      assert %Axon.Loop.State{} =
               Axon.input("input", shape: {nil, 8})
               |> Axon.dense(3)
               |> Loop.trainer(:mean_squared_error, :sgd, log: 0, validate_inputs: false)
               |> Loop.run(data, Axon.ModelState.empty())
    end

    test "raises a clear error when targets and predictions have different shapes" do
      data = [{Nx.iota({8, 4}, type: :f32), Nx.iota({8, 2}, type: :f32)}]

      assert_raise ArgumentError,
                   ~r/targets given to Axon.Losses.mean_squared_error\/3 have shape \{8, 2\} but the model prediction has shape \{8, 3\}/,
                   fn ->
                     Axon.input("input", shape: {nil, 4})
                     |> Axon.dense(3)
                     |> Loop.trainer(:mean_squared_error, :sgd, log: 0)
                     |> Loop.run(data, Axon.ModelState.empty())
                   end
    end

    test "points at the batch axis when inputs and targets are batched differently" do
      data = [{Nx.iota({8, 4}, type: :f32), Nx.iota({4, 3}, type: :f32)}]

      assert_raise ArgumentError, ~r/batch axes differ \(4 vs 8\)/, fn ->
        Axon.input("input", shape: {nil, 4})
        |> Axon.dense(3)
        |> Loop.trainer(:mean_squared_error, :sgd, log: 0)
        |> Loop.run(data, Axon.ModelState.empty())
      end
    end

    test "suggests one-hot encoding for categorical_cross_entropy with integer labels" do
      labels = Nx.tensor([[0], [1], [2], [0], [1], [2], [0], [1]])
      data = [{Nx.iota({8, 4}, type: :f32), labels}]

      message =
        assert_raise ArgumentError,
                     ~r/have shape \{8, 1\} but the model prediction has shape \{8, 3\}/,
                     fn ->
                       Axon.input("input", shape: {nil, 4})
                       |> Axon.dense(3, activation: :softmax)
                       |> Loop.trainer(:categorical_cross_entropy, :sgd, log: 0)
                       |> Loop.run(data, Axon.ModelState.empty())
                     end

      assert message.message =~ "one-hot encode"
      assert message.message =~ "sparse: true"
    end

    test "does not check shapes for custom loss functions" do
      labels = Nx.tensor([[0], [1], [2], [0], [1], [2], [0], [1]])
      data = [{Nx.iota({8, 4}, type: :f32), labels}]

      loss_fn = &Axon.Losses.categorical_cross_entropy(&1, &2, sparse: true, reduction: :mean)

      assert %State{epoch: 1, event_counts: %{iteration_completed: %{total: 1}}} =
               Axon.input("input", shape: {nil, 4})
               |> Axon.dense(3, activation: :softmax)
               |> Loop.trainer(loss_fn, :sgd, log: 0)
               |> Loop.run(data, Axon.ModelState.empty())
    end

    test "raises when a built-in loss is used with a container output" do
      model =
        Axon.container({Axon.input("a", shape: {nil, 1}), Axon.input("b", shape: {nil, 2})})

      inputs = %{"a" => Nx.iota({8, 1}, type: :f32), "b" => Nx.iota({8, 2}, type: :f32)}
      targets = {Nx.iota({8, 1}, type: :f32), Nx.iota({8, 2}, type: :f32)}

      assert_raise ArgumentError,
                   ~r/expected the targets and the model prediction to be tensors/,
                   fn ->
                     model
                     |> Loop.trainer(:mean_squared_error, :sgd, log: 0)
                     |> Loop.run([{inputs, targets}], Axon.ModelState.empty())
                   end
    end

    test "raises when a multi-output loss list gets non-tuple targets" do
      model =
        Axon.container({Axon.input("a", shape: {nil, 1}), Axon.input("b", shape: {nil, 2})})

      inputs = %{"a" => Nx.iota({8, 1}, type: :f32), "b" => Nx.iota({8, 2}, type: :f32)}
      losses = [mean_squared_error: 0.5, mean_absolute_error: 0.5]

      assert_raise ArgumentError, ~r/tuples with 2 elements/, fn ->
        model
        |> Loop.trainer(losses, :sgd, log: 0)
        |> Loop.run([{inputs, Nx.iota({8, 1}, type: :f32)}], Axon.ModelState.empty())
      end

      targets = {Nx.iota({8, 1}, type: :f32), Nx.iota({8, 2}, type: :f32)}

      assert %State{epoch: 1, event_counts: %{iteration_completed: %{total: 1}}} =
               model
               |> Loop.trainer(losses, :sgd, log: 0)
               |> Loop.run([{inputs, targets}], Axon.ModelState.empty())
    end

    test "accepts a loss function that returns a number" do
      data = [{Nx.iota({8, 4}, type: :f32), Nx.iota({8, 3}, type: :f32)}]

      assert %State{epoch: 1, step_state: %{loss: loss}} =
               Axon.input("input", shape: {nil, 4})
               |> Axon.dense(3)
               |> Loop.trainer(fn _y_true, _y_pred -> 1.0 end, :sgd, log: 0)
               |> Loop.run(data, Axon.ModelState.empty())

      assert Nx.to_number(loss) == 1.0
    end

    test "raises when the loss function does not return a scalar" do
      data = [{Nx.iota({8, 4}, type: :f32), Nx.iota({8, 3}, type: :f32)}]
      loss_fn = fn y_true, y_pred -> Nx.subtract(y_true, y_pred) end

      assert_raise ArgumentError,
                   ~r/expected the loss function to return a scalar tensor, got #Nx.Tensor<\s*f32\[8\]\[3\]/,
                   fn ->
                     Axon.input("input", shape: {nil, 4})
                     |> Axon.dense(3)
                     |> Loop.trainer(loss_fn, :sgd, log: 0)
                     |> Loop.run(data, Axon.ModelState.empty())
                   end
    end

    test "logs epoch and iteration" do
      model = Axon.input("input", shape: {nil, 1}) |> Axon.dense(1)
      data = [{Nx.tensor([[1.0]]), Nx.tensor([[2.0]])}]

      loop = Axon.Loop.trainer(model, :mean_squared_error, :sgd, log: 1)

      output =
        ExUnit.CaptureIO.capture_io(fn ->
          Axon.Loop.run(loop, data, Axon.ModelState.empty(), epochs: 2)
        end)

      assert output =~ "Epoch: 0, Iteration: 0, loss:"
      assert output =~ "Epoch: 1, Iteration: 0, loss:"
      refute output =~ "Batch"
    end

    test "trainer/3 accepts an objective function" do
      model = objective_model()
      data = objective_data()

      objective = fn forward_fn, model_state, inp, tar ->
        %{prediction: y_pred} = out = forward_fn.(model_state, inp)
        penalty = model_state.data["dense_0"]["kernel"] |> Nx.pow(2) |> Nx.sum()
        loss = Axon.Losses.mean_squared_error(tar, y_pred, reduction: :mean)
        {Nx.add(loss, Nx.multiply(1.0e-3, penalty)), out}
      end

      ExUnit.CaptureIO.capture_io(fn ->
        result =
          model
          |> Axon.Loop.trainer(objective, :sgd)
          |> Axon.Loop.metric(:mean_absolute_error)
          |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 2)

        send(self(), {:result, result})
      end)

      assert_receive {:result, result}

      assert %Axon.Loop.State{
               metrics: %{1 => %{"loss" => loss, "mean_absolute_error" => _}},
               step_state: %{model_state: %Axon.ModelState{}}
             } = result

      assert Nx.shape(loss) == {}
      assert Nx.type(loss) == {:f, 32}
      assert is_float(Nx.to_number(loss))
    end

    test "trainer/3 reports the objective's loss and validates custom metric transforms" do
      model = objective_model()
      [batch, validation_batch | _] = objective_data()
      {x, y} = batch
      {validation_x, validation_y} = validation_batch

      {init_fn, predict_fn} = Axon.build(model)
      initial_state = init_fn.(x, Axon.ModelState.empty())

      penalty = fn model_state ->
        model_state.data["dense_0"]["kernel"] |> Nx.pow(2) |> Nx.sum() |> Nx.multiply(1.0e-3)
      end

      objective = fn forward_fn, model_state, inp, tar ->
        %{prediction: y_pred} = out = forward_fn.(model_state, inp)
        loss = Axon.Losses.mean_squared_error(tar, y_pred, reduction: :mean)
        {Nx.add(loss, penalty.(model_state)), out}
      end

      doubled_error = fn y_true, y_pred ->
        Axon.Metrics.mean_absolute_error(y_true, Nx.multiply(y_pred, 2))
      end

      ExUnit.CaptureIO.capture_io(fn ->
        result =
          model
          |> Loop.trainer(objective, Polaris.Optimizers.sgd(learning_rate: 0.1))
          |> Loop.metric(
            &Axon.Metrics.mean_absolute_error/2,
            "doubled_error",
            :running_average,
            &[&1.y_true, Nx.multiply(&1.y_pred, 2)]
          )
          |> Loop.validate(model, [validation_batch])
          |> Loop.run([batch], initial_state)

        send(self(), {:result, result})
      end)

      assert_receive {:result, %State{metrics: %{0 => metrics}, step_state: step_state}}

      initial_prediction = predict_fn.(initial_state, x)

      expected_loss =
        y
        |> Axon.Losses.mean_squared_error(initial_prediction, reduction: :mean)
        |> Nx.add(penalty.(initial_state))

      assert_all_close(metrics["loss"], expected_loss)
      assert_all_close(metrics["doubled_error"], doubled_error.(y, initial_prediction))

      trained_prediction = predict_fn.(step_state.model_state, validation_x)

      assert_all_close(
        metrics["validation_doubled_error"],
        doubled_error.(validation_y, trained_prediction)
      )
    end

    test "trainer/3 rejects a function which is neither a loss nor an objective" do
      model = objective_model()

      assert_raise ArgumentError, ~r/arity-4 objective function/, fn ->
        Axon.Loop.trainer(model, fn _, _, _, _, _ -> Nx.tensor(0.0) end, :sgd)
      end
    end
  end

  describe "evaluator" do
    test "returns clear error on bad inputs" do
      model = Axon.input("input")
      data = Stream.repeatedly(fn -> Nx.tensor(5) end)

      assert_raise ArgumentError, ~r/invalid arguments/, fn ->
        model
        |> Axon.Loop.evaluator()
        |> Axon.Loop.run(data, %{})
      end
    end
  end

  describe "events" do
    def run_dummy_loop!(event, epochs, iterations) do
      model = Axon.input("foo")

      data =
        Stream.repeatedly(fn ->
          xs = Nx.tensor([[Enum.random(0..10)]])
          ys = Nx.greater(xs, 5)
          {xs, ys}
        end)

      model
      |> Axon.Loop.trainer(:binary_cross_entropy, :sgd)
      |> send_handler(event)
      |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: epochs, iterations: iterations)
    end

    def send_handler(loop, event) do
      Axon.Loop.handle_event(loop, event, fn state ->
        send(self(), event)
        {:continue, state}
      end)
    end

    def send_event_counts_handler(loop, event) do
      Axon.Loop.handle_event(loop, event, fn state ->
        send(self(), {event, state.event_counts})
        {:continue, state}
      end)
    end

    def continue_handler(loop, event) do
      Axon.Loop.handle_event(loop, event, &{:continue, &1})
    end

    test "fires correctly on :started" do
      ExUnit.CaptureIO.capture_io(fn ->
        run_dummy_loop!(:started, 5, 10)

        assert_received :started
        refute_received :started
      end)
    end

    test "fires correctly on :epoch_started" do
      ExUnit.CaptureIO.capture_io(fn ->
        run_dummy_loop!(:epoch_started, 5, 10)
      end)

      for _ <- 1..5 do
        assert_received :epoch_started
      end

      refute_received :epoch_started
    end

    test "fires correctly on :epoch_completed" do
      ExUnit.CaptureIO.capture_io(fn ->
        run_dummy_loop!(:epoch_completed, 5, 10)
      end)

      for _ <- 1..5 do
        assert_received :epoch_completed
      end

      refute_received :epoch_completed
    end

    test "fires correctly on :iteration_started" do
      ExUnit.CaptureIO.capture_io(fn ->
        run_dummy_loop!(:iteration_started, 5, 10)
      end)

      for _ <- 1..50 do
        assert_received :iteration_started
      end

      refute_received :iteration_started
    end

    test "fires correctly on :iteration_completed" do
      ExUnit.CaptureIO.capture_io(fn ->
        run_dummy_loop!(:iteration_completed, 5, 10)
      end)

      for _ <- 1..50 do
        assert_received :iteration_completed
      end

      refute_received :iteration_completed
    end

    test "fires correctly on :epoch_halted" do
      model = Axon.input("foo")

      data =
        Stream.repeatedly(fn ->
          xs = Nx.tensor([[Enum.random(0..10)]])
          ys = Nx.greater(xs, 5)
          {xs, ys}
        end)

      ExUnit.CaptureIO.capture_io(fn ->
        model
        |> Axon.Loop.trainer(:binary_cross_entropy, :sgd)
        |> Axon.Loop.handle_event(:iteration_completed, fn state ->
          {:halt_epoch, state}
        end)
        |> send_handler(:epoch_halted)
        |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 5, iterations: 10)
      end)

      for _ <- 1..5 do
        assert_received :epoch_halted
      end

      refute_received :epoch_halted
    end

    test "events fire in order" do
      model = Axon.input("foo")

      data =
        Stream.repeatedly(fn ->
          xs = Nx.tensor([[Enum.random(0..10)]])
          ys = Nx.greater(xs, 5)
          {xs, ys}
        end)

      ExUnit.CaptureIO.capture_io(fn ->
        model
        |> Axon.Loop.trainer(:binary_cross_entropy, :sgd)
        |> send_handler(:started)
        |> send_handler(:epoch_started)
        |> send_handler(:iteration_started)
        |> send_handler(:iteration_completed)
        |> send_handler(:epoch_completed)
        |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 1, iterations: 1)
      end)

      assert_received :started
      assert_received :epoch_started
      assert_received :iteration_started
      assert_received :iteration_completed
      assert_received :epoch_completed

      refute_received _
    end

    test "events are counted correctly" do
      model = Axon.input("foo")

      data =
        Stream.repeatedly(fn ->
          xs = Nx.tensor([[Enum.random(0..10)]])
          ys = Nx.greater(xs, 5)
          {xs, ys}
        end)

      ExUnit.CaptureIO.capture_io(fn ->
        # loop with multiple :iteration_started handlers to test that
        # the event counts are only incremented once per event
        model
        |> Axon.Loop.trainer(:binary_cross_entropy, :sgd)
        |> send_event_counts_handler(:started)
        |> send_event_counts_handler(:epoch_started)
        |> continue_handler(:iteration_started)
        |> continue_handler(:iteration_started)
        |> send_event_counts_handler(:epoch_completed)
        |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 2, iterations: 10)
      end)

      assert_received {:started,
                       %{
                         started: 1
                       }}

      assert_received {:epoch_started,
                       %{
                         started: 1,
                         epoch_started: 1
                       }}

      assert_received {:epoch_completed,
                       %{
                         started: 1,
                         epoch_started: 1,
                         epoch_completed: 1,
                         iteration_started: %{total: 10, epoch: 0},
                         iteration_completed: %{total: 10, epoch: 0}
                       }}

      assert_received {:epoch_started,
                       %{
                         started: 1,
                         epoch_started: 2,
                         epoch_completed: 1,
                         iteration_started: %{total: 10, epoch: 0},
                         iteration_completed: %{total: 10, epoch: 0}
                       }}

      assert_received {:epoch_completed,
                       %{
                         started: 1,
                         epoch_started: 2,
                         epoch_completed: 2,
                         iteration_started: %{total: 20, epoch: 0},
                         iteration_completed: %{total: 20, epoch: 0}
                       }}

      refute_received _
    end
  end

  describe "filters" do
    def run_dummy_loop!(event, filter, epochs, iterations) do
      model = Axon.input("foo")

      data =
        Stream.repeatedly(fn ->
          xs = Nx.tensor([[Enum.random(0..10)]])
          ys = Nx.greater(xs, 5)
          {xs, ys}
        end)

      model
      |> Axon.Loop.trainer(:binary_cross_entropy, :sgd, log: -1)
      |> send_handler(event, filter)
      |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: epochs, iterations: iterations)
    end

    def send_handler(loop, event, filter) do
      Axon.Loop.handle_event(
        loop,
        event,
        fn state ->
          send(self(), event)
          {:continue, state}
        end,
        filter
      )
    end

    test "supports an :always filter" do
      run_dummy_loop!(:iteration_started, :always, 5, 10)

      for _ <- 1..50 do
        assert_received :iteration_started
      end

      refute_received :iteration_started
    end

    test "supports an every: n filter" do
      run_dummy_loop!(:iteration_started, [every: 2], 5, 10)

      for _ <- 1..25 do
        assert_received :iteration_started
      end

      refute_received :iteration_started

      run_dummy_loop!(:iteration_completed, [every: 3], 3, 10)

      for _ <- 1..10 do
        assert_received :iteration_completed
      end

      refute_received :iteration_completed
    end

    test "supports after: n filter" do
      run_dummy_loop!(:iteration_started, [after: 10], 5, 10)

      for _ <- 1..40 do
        assert_received :iteration_started
      end

      refute_received :iteration_started

      run_dummy_loop!(:iteration_completed, [after: 10], 5, 10)

      for _ <- 1..40 do
        assert_received :iteration_completed
      end

      refute_received :iteration_completed
    end

    test "supports before: n filter" do
      run_dummy_loop!(:iteration_started, [before: 10], 5, 10)

      for _ <- 1..9 do
        assert_received :iteration_started
      end

      refute_received :iteration_started

      run_dummy_loop!(:iteration_completed, [before: 10], 5, 10)

      for _ <- 1..9 do
        assert_received :iteration_completed
      end

      refute_received :iteration_completed
    end

    test "supports once: n filter" do
      run_dummy_loop!(:iteration_started, [once: 30], 5, 10)

      assert_received :iteration_started
      refute_received :iteration_started

      run_dummy_loop!(:iteration_completed, [once: 30], 5, 10)

      assert_received :iteration_completed
      refute_received :iteration_completed
    end

    test "supports hybrid filter" do
      run_dummy_loop!(:iteration_started, [every: 2, after: 10, before: 40], 5, 10)

      for _ <- 1..15 do
        assert_received :iteration_started
      end

      refute_received :iteration_started
    end

    test "supports :first filter" do
      run_dummy_loop!(:iteration_started, :first, 5, 10)

      assert_received :iteration_started
      refute_received :iteration_started
    end

    test "supports function filter" do
      fun = fn
        %{event_counts: counts}, event -> counts[event][:total] == 5
      end

      run_dummy_loop!(:iteration_started, fun, 5, 10)

      assert_received :iteration_started
      refute_received :iteration_started
    end
  end

  describe "serialization" do
    test "serialize_state/deserialize_state preserve loop state" do
      model = Axon.input("input", shape: {nil, 1}) |> Axon.dense(2)
      optimizer = Polaris.Optimizers.adam(learning_rate: 1.0e-2)
      loss = :binary_cross_entropy

      {init_fn, _} = Axon.Loop.train_step(model, loss, optimizer)
      step_state = init_fn.({Nx.tensor([[1]]), Nx.tensor([[1, 0]])}, Axon.ModelState.empty())
      state = %State{step_state: step_state}

      serialized = Axon.Loop.serialize_state(state)
      %State{step_state: deserialized_step_state} = Axon.Loop.deserialize_state(serialized)

      assert_equal(step_state, deserialized_step_state)
    end

    test "serialize_state/deserialize_state preserve parameter constraints" do
      model = Axon.input("input", shape: {nil, 1}) |> Axon.dense(2, name: "dense_0")
      {init_fn, _} = Axon.Loop.train_step(model, :mean_squared_error, :sgd)

      step_state =
        init_fn.({Nx.tensor([[1.0]]), Nx.tensor([[1.0, 1.0]])}, Axon.ModelState.empty())

      model_state =
        Axon.ModelState.constrain(
          step_state.model_state,
          &match?(["dense_0", "kernel"], &1),
          Axon.Constraints.non_negative()
        )

      negative = Nx.broadcast(-1.0, {1, 2})
      model_state = put_in(model_state, [Access.key!(:data), "dense_0", "kernel"], negative)
      state = %State{step_state: %{step_state | model_state: model_state}}

      serialized = Axon.Loop.serialize_state(state)
      %State{step_state: deserialized_step_state} = Axon.Loop.deserialize_state(serialized)

      assert_equal(state.step_state, deserialized_step_state)
      assert %{"dense_0" => %{"kernel" => f}} = deserialized_step_state.model_state.constraints
      assert is_function(f, 1)

      applied = Axon.ModelState.apply_constraints(deserialized_step_state.model_state)
      assert_equal(applied.data["dense_0"]["kernel"], Nx.broadcast(0.0, {1, 2}))
    end

    test "serialize_state/deserialize_state preserve loop state with step state serialization" do
      serialize_fn = fn step_state, opts -> :erlang.term_to_binary(step_state, opts) end
      deserialize_fn = fn binary, opts -> :erlang.binary_to_term(binary, opts) end

      init_fn = fn _data, _state -> %{foo: Nx.tensor(1)} end
      step_state = init_fn.(Nx.tensor(1), Axon.ModelState.empty())
      state = %State{step_state: step_state}

      serialized = Axon.Loop.serialize_state(state, serialize_step_state: serialize_fn)

      %State{step_state: deserialized_step_state} =
        Axon.Loop.deserialize_state(serialized, deserialize_step_state: deserialize_fn)

      assert_equal(step_state, deserialized_step_state)
    end
  end

  describe "checkpoint" do
    setup do
      File.rm_rf!("checkpoint")
      File.rm_rf!("checkpoint_custom_path")

      loop =
        Axon.input("input", shape: {nil, 1})
        |> Axon.dense(1)
        |> Loop.trainer(:binary_cross_entropy, :sgd, log: 0)

      [loop: loop]
    end

    test "saves a checkpoint on each epoch", %{loop: loop} do
      loop
      |> Loop.checkpoint()
      |> Loop.run([{Nx.tensor([[1]]), Nx.tensor([[2]])}], Axon.ModelState.empty(), epochs: 3)

      assert ["checkpoint_0_1.ckpt", "checkpoint_1_1.ckpt", "checkpoint_2_1.ckpt"] ==
               File.ls!("checkpoint") |> Enum.sort()
    end

    test "saves a checkpoint on custom events", %{loop: loop} do
      data = List.duplicate({Nx.iota({1, 1}), Nx.iota({1, 1})}, 5)

      assert %Axon.Loop.State{
               epoch: 3,
               iteration: 0,
               event_counts: %{iteration_completed: %{total: 15}}
             } =
               loop
               |> Loop.checkpoint(event: :iteration_completed, filter: [every: {:epoch, 2}])
               |> Loop.run(data, Axon.ModelState.empty(), epochs: 3)

      assert [
               "checkpoint_0_0.ckpt",
               "checkpoint_0_2.ckpt",
               "checkpoint_0_4.ckpt",
               "checkpoint_1_0.ckpt",
               "checkpoint_1_2.ckpt",
               "checkpoint_1_4.ckpt",
               "checkpoint_2_0.ckpt",
               "checkpoint_2_2.ckpt",
               "checkpoint_2_4.ckpt"
             ] ==
               File.ls!("checkpoint") |> Enum.sort()
    end

    test "uses the custom file_pattern function", %{loop: loop} do
      loop
      |> Loop.checkpoint(file_pattern: &"ckp_#{&1.epoch}.ckpt")
      |> Loop.run([{Nx.tensor([[1]]), Nx.tensor([[2]])}], Axon.ModelState.empty(), epochs: 3)

      assert ["ckp_0.ckpt", "ckp_1.ckpt", "ckp_2.ckpt"] ==
               File.ls!("checkpoint") |> Enum.sort()
    end

    test "uses a custom path", %{loop: loop} do
      loop
      |> Loop.checkpoint(path: "checkpoint_custom_path")
      |> Loop.run([{Nx.tensor([[1]]), Nx.tensor([[2]])}], Axon.ModelState.empty(), epochs: 3)

      assert ["checkpoint_0_1.ckpt", "checkpoint_1_1.ckpt", "checkpoint_2_1.ckpt"] ==
               File.ls!("checkpoint_custom_path") |> Enum.sort()
    end

    test "with :criteria, saves checkpoint after :patience is exceeded when metric stops improving",
         %{loop: loop} do
      loop
      |> Loop.handle_event(:epoch_completed, fn
        %{epoch: 0} = state ->
          state = %{state | metrics: Map.put(state.metrics, "loss", Nx.tensor(15))}
          {:continue, state}

        %{epoch: 1} = state ->
          # loss is improved (15 -> 10)
          # since_last_improvement = 0
          state = %{state | metrics: Map.put(state.metrics, "loss", Nx.tensor(10))}
          {:continue, state}

        %{epoch: 2} = state ->
          # loss is improved (10 -> 5)
          # since_last_improvement = 0
          state = %{state | metrics: Map.put(state.metrics, "loss", Nx.tensor(5))}
          {:continue, state}

        %{epoch: 3} = state ->
          # loss is NOT improved (5 -> 5)
          # since_last_improvement = 1
          state = %{state | metrics: Map.put(state.metrics, "loss", Nx.tensor(5))}
          {:continue, state}

        %{epoch: 4} = state ->
          # loss is NOT improved (5 -> 5)
          # since_last_improvement = 2
          state = %{state | metrics: Map.put(state.metrics, "loss", Nx.tensor(5))}
          {:continue, state}

        %{epoch: 5} = state ->
          # loss is NOT improved (5 -> 5)
          # since_last_improvement = 0 (goes back to 0 and waits for improvement)
          state = %{state | metrics: Map.put(state.metrics, "loss", Nx.tensor(5))}
          {:continue, state}
      end)
      |> Loop.checkpoint(criteria: "loss", mode: :min, patience: 2)
      |> Loop.run([{Nx.tensor([[0]]), Nx.tensor([[1]])}], Axon.ModelState.empty(), epochs: 6)

      # checkpoint_{epoch}_{iteration}.ckpt
      assert ["checkpoint_5_1.ckpt"] == File.ls!("checkpoint")
    end
  end

  describe "from_state" do
    test "resumes a checkpoint saved before batch inputs were stored" do
      model = Axon.input("input")
      loop = Loop.trainer(model, :mean_squared_error, :sgd, log: 0)
      inputs = Nx.tensor([[1.0]])
      batch = {inputs, Nx.tensor([[3.0]])}
      state = Loop.run(loop, [batch], Axon.ModelState.empty())

      restored =
        %{state | step_state: Map.delete(state.step_state, :x)}
        |> Loop.serialize_state()
        |> Loop.deserialize_state()

      resumed = loop |> Loop.from_state(restored) |> Loop.run([batch, batch])
      assert_equal(resumed.step_state.x, inputs)
      assert_equal(resumed.step_state.i, Nx.u64(3))
    end

    test "resumes training from state" do
      model = Axon.input("input") |> Axon.dense(1)

      data =
        Stream.repeatedly(fn ->
          xs = Nx.tensor([[Enum.random(0..10)]])
          ys = Nx.greater(xs, 5)
          {xs, ys}
        end)

      ExUnit.CaptureIO.capture_io(fn ->
        state1 =
          model
          |> Axon.Loop.trainer(:binary_cross_entropy, :sgd)
          |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 3, iterations: 5)

        model
        |> Axon.Loop.trainer(:binary_cross_entropy, :sgd)
        |> Axon.Loop.from_state(state1)
        |> Axon.Loop.handle_event(:epoch_completed, fn %{epoch: epoch} = state ->
          assert epoch >= 3
          {:continue, state}
        end)
        |> Axon.Loop.run(data, epochs: 5, iterations: 5)
      end)
    end
  end

  describe "validate" do
    test "uses validation inputs for losses and custom metric fields" do
      model = Axon.input("input")

      batch = fn weight ->
        {%{"input" => Nx.tensor([[1.0]]), "weight" => Nx.tensor([[weight]])}, Nx.tensor([[3.0]])}
      end

      loss = fn target, prediction, x ->
        Nx.mean(Nx.multiply(Nx.subtract(target, prediction), x["weight"]))
      end

      metric = fn _target, x -> Nx.mean(x["weight"]) end

      ExUnit.CaptureIO.capture_io(fn ->
        state =
          model
          |> Loop.trainer(loss, :sgd, log: 0)
          |> Loop.metric(metric, "weight", :running_average, [:y_true, :x])
          |> Loop.validate(model, [batch.(3.0)])
          |> Loop.run([batch.(1.0)], Axon.ModelState.empty())

        assert_equal(state.metrics[0]["loss"], Nx.tensor(2.0))
        assert_equal(state.metrics[0]["weight"], Nx.tensor(1.0))
        assert_equal(state.metrics[0]["validation_weight"], Nx.tensor(3.0))
        assert_equal(state.metrics[0]["validation_loss"], Nx.tensor(6.0))
      end)
    end

    test "keeps a metric's accumulator and transform" do
      model = Axon.input("input", shape: {nil, 1})

      # the metric looks at the targets only and sums them across batches
      sum_targets = fn y_true -> Nx.sum(y_true) end

      loop =
        model
        |> Loop.trainer(:mean_squared_error, :sgd, log: 0)
        |> Loop.metric(sum_targets, "target_sum", :running_sum, [:y_true])
        |> Loop.validate(model, [
          {Nx.tensor([[1.0]]), Nx.tensor([[2.0]])},
          {Nx.tensor([[1.0]]), Nx.tensor([[3.0]])}
        ])

      assert %State{metrics: %{0 => metrics}} =
               Loop.run(loop, [{Nx.tensor([[1.0]]), Nx.tensor([[1.0]])}], %{}, epochs: 1)

      assert_equal(metrics["validation_target_sum"], Nx.tensor(5.0))
    end

    test "adds validation_* metrics to metrics map" do
      model = Axon.input("input") |> Axon.dense(1)

      data =
        Stream.repeatedly(fn ->
          xs = Nx.tensor([[Enum.random(0..10)]])
          ys = Nx.greater(xs, 5)
          {xs, ys}
        end)

      ExUnit.CaptureIO.capture_io(fn ->
        model
        |> Axon.Loop.trainer(:binary_cross_entropy, :sgd)
        |> Axon.Loop.metric(:accuracy)
        |> Axon.Loop.validate(model, Enum.take(data, 5))
        |> Axon.Loop.handle_event(
          :epoch_completed,
          fn %{metrics: metrics} = state ->
            assert Map.has_key?(metrics, "validation_accuracy")
            {:continue, state}
          end,
          fn %{epoch: epoch}, _ -> epoch == 1 end
        )
        |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 5, iterations: 5)
      end)
    end

    test "skips the loss of a loop trained with an objective" do
      model = objective_model()
      data = objective_data()

      objective = fn forward_fn, model_state, inp, tar ->
        %{prediction: y_pred} = out = forward_fn.(model_state, inp)
        {Axon.Losses.mean_squared_error(tar, y_pred, reduction: :mean), out}
      end

      ExUnit.CaptureIO.capture_io(fn ->
        model
        |> Axon.Loop.trainer(objective, :sgd)
        |> Axon.Loop.metric(:mean_absolute_error)
        |> Axon.Loop.validate(model, data)
        |> Axon.Loop.handle_event(:epoch_completed, fn %{metrics: metrics} = state ->
          assert Map.has_key?(metrics, "validation_mean_absolute_error")
          refute Map.has_key?(metrics, "validation_loss")
          {:continue, state}
        end)
        |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 2)
      end)
    end
  end

  describe "buffer donation" do
    defp donation_model,
      do: Axon.input("input", shape: {nil, 4}) |> Axon.dense(8) |> Axon.dense(1)

    defp donation_data do
      for i <- 1..4 do
        xs = Nx.iota({2, 4}, type: :f32) |> Nx.add(i)
        {xs, Nx.sum(xs, axes: [1], keep_axes: true)}
      end
    end

    defp donation_init_state(model, data) do
      {init_fn, _} = Axon.build(model)
      [{xs, _} | _] = data
      Nx.Defn.jit_apply(init_fn, [xs, Axon.ModelState.empty()])
    end

    # Runs every tensor in `container` through `fun`, returning the results.
    defp map_leaves(container, fun) do
      {_, acc} =
        Nx.Defn.Composite.traverse(container, [], fn tensor, acc ->
          {tensor, [fun.(tensor) | acc]}
        end)

      acc
    end

    test "the state a donating loop returns is not itself donatable" do
      model = donation_model()
      data = donation_data()

      ExUnit.CaptureIO.capture_io(fn ->
        result =
          model
          |> Axon.Loop.trainer(:mean_squared_error, Polaris.Optimizers.adam(learning_rate: 0.01))
          |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 2, donate_state?: true)

        send(self(), {:result, result})
      end)

      assert_receive {:result, result}

      # Otherwise the mark would follow the caller out of the loop and donate
      # buffers they never offered on their next `Nx.Defn.jit` call.
      assert map_leaves(result.step_state, &Nx.donatable?/1) |> Enum.uniq() == [false]
    end

    test "donating state does not change the parameters a loop converges to" do
      model = donation_model()
      data = donation_data()
      init_state = donation_init_state(model, data)

      run = fn donate? ->
        ExUnit.CaptureIO.capture_io(fn ->
          %Axon.Loop.State{step_state: %{model_state: model_state}} =
            model
            |> Axon.Loop.trainer(
              :mean_squared_error,
              Polaris.Optimizers.adam(learning_rate: 0.01)
            )
            |> Axon.Loop.run(data, Nx.backend_copy(init_state),
              epochs: 3,
              donate_state?: donate?
            )

          send(self(), {:result, model_state})
        end)

        assert_receive {:result, result}
        result
      end

      donated = run.(true)
      kept = run.(false)

      # Buffer donation changes float32 rounding on Torchx (differences of
      # about 6.0e-8 in a seeded run), so only that backend gets a tolerance.
      case Nx.default_backend() do
        {Torchx.Backend, _} ->
          assert assert_all_close(donated, kept, atol: 1.0e-6, rtol: 1.0e-6)

        _ ->
          assert_equal(donated, kept)
      end
    end

    test "donating state works when the loop is not JIT compiled" do
      model = donation_model()
      data = donation_data()

      ExUnit.CaptureIO.capture_io(fn ->
        assert %Axon.Loop.State{step_state: %{model_state: %Axon.ModelState{}}} =
                 model
                 |> Axon.Loop.trainer(:mean_squared_error, :sgd)
                 |> Axon.Loop.run(data, Axon.ModelState.empty(),
                   epochs: 2,
                   donate_state?: true,
                   jit_compile?: false
                 )
      end)
    end

    test "donating state works with frozen parameters and stateful layers" do
      model =
        Axon.input("input", shape: {nil, 4})
        |> Axon.dense(8)
        |> Axon.batch_norm()
        |> Axon.dense(1)

      data = donation_data()

      frozen_state =
        model
        |> donation_init_state(data)
        |> Axon.ModelState.freeze(fn [layer | _] -> layer == "dense_0" end)

      run = fn donate? ->
        ExUnit.CaptureIO.capture_io(fn ->
          %Axon.Loop.State{step_state: %{model_state: model_state}} =
            model
            |> Axon.Loop.trainer(:mean_squared_error, :sgd)
            |> Axon.Loop.run(data, Nx.backend_copy(frozen_state),
              epochs: 2,
              donate_state?: donate?
            )

          send(self(), {:result, model_state})
        end)

        assert_receive {:result, result}
        result
      end

      # Frozen parameters are read but never updated, so they can only be
      # donated to an output which is the argument itself, and the running
      # statistics of a stateful layer are updated outside the optimizer.
      assert_equal(run.(true), run.(false))
    end

    test "donating state does not affect loops run from event handlers" do
      model = donation_model()
      data = donation_data()

      ExUnit.CaptureIO.capture_io(fn ->
        model
        |> Axon.Loop.trainer(:mean_squared_error, :sgd)
        |> Axon.Loop.metric(:mean_absolute_error)
        |> Axon.Loop.validate(model, data)
        |> Axon.Loop.handle_event(:epoch_completed, fn %{metrics: metrics} = state ->
          assert Map.has_key?(metrics, "validation_mean_absolute_error")
          {:continue, state}
        end)
        |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 2, donate_state?: true)
      end)
    end

    @tag :exla_only
    test "donated model state and optimizer state buffers are consumed by the next step" do
      model = donation_model()
      data = donation_data()

      # Capture the state produced by the first iteration, then check whether
      # the buffers behind it survive the iterations that follow.
      {:ok, captured} = Agent.start_link(fn -> nil end)

      capture = fn %State{iteration: iteration, step_state: step_state} = state ->
        if iteration == 0 do
          Agent.update(captured, fn nil ->
            Map.take(step_state, [:model_state, :optimizer_state])
          end)
        end

        {:continue, state}
      end

      run = fn donate? ->
        Agent.update(captured, fn _ -> nil end)

        ExUnit.CaptureIO.capture_io(fn ->
          model
          |> Axon.Loop.trainer(:mean_squared_error, Polaris.Optimizers.adam(learning_rate: 0.01))
          |> Axon.Loop.handle_event(:iteration_completed, capture)
          |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 1, donate_state?: donate?)
        end)

        captured
        |> Agent.get(& &1)
        |> map_leaves(&Nx.backend_deallocate/1)
        |> Enum.uniq()
      end

      assert run.(true) == [:already_deallocated]
      assert run.(false) == [:ok]
    end

    @tag :exla_only
    test "donating state does not consume the state the loop was given" do
      model = donation_model()
      data = donation_data()
      init_state = donation_init_state(model, data)

      ExUnit.CaptureIO.capture_io(fn ->
        model
        |> Axon.Loop.trainer(:mean_squared_error, :sgd)
        |> Axon.Loop.run(data, init_state, epochs: 1, donate_state?: true)
      end)

      # `init_fn` copies the state it is given into the step state, so the
      # tensors the caller passed in are not the ones being donated.
      assert map_leaves(init_state, &Nx.backend_deallocate/1) |> Enum.uniq() == [:ok]
    end
  end

  describe "early_stop" do
    test "adds correct handler metadata to loop state" do
      model = Axon.input("input") |> Axon.dense(1)

      data =
        Stream.repeatedly(fn ->
          xs = Nx.tensor([[Enum.random(0..10)]])
          ys = Nx.greater(xs, 5)
          {xs, ys}
        end)

      ExUnit.CaptureIO.capture_io(fn ->
        model
        |> Axon.Loop.trainer(:binary_cross_entropy, :sgd)
        |> Axon.Loop.metric(:accuracy)
        |> Axon.Loop.validate(model, Enum.take(data, 5))
        |> Axon.Loop.early_stop("validation_accuracy", mode: :max)
        |> Axon.Loop.handle_event(
          :epoch_completed,
          fn %{handler_metadata: meta} = state ->
            assert %{early_stop: %{"validation_accuracy" => _, :since_last_improvement => _}} =
                     meta

            {:continue, state}
          end,
          fn %{epoch: epoch}, _ -> epoch == 1 end
        )
        |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 5, iterations: 5)
      end)
    end

    test "early stops if metric does not improve with mode max" do
      model = Axon.input("input") |> Axon.dense(1)

      data =
        Stream.repeatedly(fn ->
          xs = Nx.tensor([[Enum.random(0..10)]])
          ys = Nx.greater(xs, 5)
          {xs, ys}
        end)

      # metric is a counter when combined with running_sum,
      # so in mode min we can always guarantee this increases
      my_metric = fn _, _ -> 1 end

      ExUnit.CaptureIO.capture_io(fn ->
        state =
          model
          |> Axon.Loop.trainer(:binary_cross_entropy, :sgd)
          |> Axon.Loop.metric(my_metric, "counter", :running_sum)
          |> Axon.Loop.early_stop("counter", mode: :min, patience: 2)
          # TODO: This API needs to change
          |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 5, iterations: 5)

        assert %{epoch: 3} = state
      end)
    end

    test "early stops if metric does not improve with mode min" do
      model = Axon.input("input") |> Axon.dense(1)

      data =
        Stream.repeatedly(fn ->
          xs = Nx.tensor([[Enum.random(0..10)]])
          ys = Nx.greater(xs, 5)
          {xs, ys}
        end)

      # metric is a counter when combined with running_sum,
      # so in mode min we can always guarantee this increases
      my_metric = fn _, _ -> -1 end

      ExUnit.CaptureIO.capture_io(fn ->
        state =
          model
          |> Axon.Loop.trainer(:binary_cross_entropy, :sgd)
          |> Axon.Loop.metric(my_metric, "counter", :running_sum)
          |> Axon.Loop.early_stop("counter", mode: :max, patience: 2)
          # TODO: This API needs to change
          |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 5, iterations: 5)

        assert %{epoch: 3} = state
      end)
    end
  end

  describe "reduce_lr_on_plateau" do
    test "adds correct handler metadata to loop state" do
      model = Axon.input("input") |> Axon.dense(1)

      data =
        Stream.repeatedly(fn ->
          xs = Nx.tensor([[Enum.random(0..10)]])
          ys = Nx.greater(xs, 5)
          {xs, ys}
        end)

      ExUnit.CaptureIO.capture_io(fn ->
        model
        |> Axon.Loop.trainer(:binary_cross_entropy, :sgd)
        |> Axon.Loop.metric(:accuracy)
        |> Axon.Loop.validate(model, Enum.take(data, 5))
        |> Axon.Loop.reduce_lr_on_plateau("validation_accuracy", mode: :max)
        |> Axon.Loop.handle_event(
          :epoch_completed,
          fn %{handler_metadata: meta} = state ->
            assert %{reduce_lr: %{"validation_accuracy" => _, :since_last_improvement => _}} =
                     meta

            {:continue, state}
          end,
          fn %{epoch: epoch}, _ -> epoch == 1 end
        )
        |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 5, iterations: 5)
      end)
    end

    test "reduces stateful learning rate by factor with mode min" do
      initial_lr = 10.0

      model = Axon.input("input") |> Axon.dense(1)

      data =
        Stream.repeatedly(fn ->
          xs = Nx.tensor([[Enum.random(0..10)]])
          ys = Nx.greater(xs, 5)
          {xs, ys}
        end)

      # metric is a counter when combined with running_sum,
      # so in mode min we can always guarantee this increases
      my_metric = fn _, _ -> 1 end

      ExUnit.CaptureIO.capture_io(fn ->
        state =
          model
          |> Axon.Loop.trainer(
            :binary_cross_entropy,
            Polaris.Optimizers.sgd(learning_rate: initial_lr)
          )
          |> Axon.Loop.metric(my_metric, "counter", :running_sum)
          |> Axon.Loop.reduce_lr_on_plateau("counter", factor: 0.5, mode: :min, patience: 2)
          # TODO: This API needs to change
          |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 7, iterations: 5)

        assert %{step_state: %{optimizer_state: optimizer_state}} = state
        # TODO: This is a strong assumption
        assert %{scale: lr} = elem(optimizer_state, 0)
        assert_all_close(lr, Nx.tensor(-2.5))
      end)
    end

    test "reduces stateful learning rate by factor with mode max" do
      initial_lr = 10.0

      model = Axon.input("input") |> Axon.dense(1)

      data =
        Stream.repeatedly(fn ->
          xs = Nx.tensor([[Enum.random(0..10)]])
          ys = Nx.greater(xs, 5)
          {xs, ys}
        end)

      # metric is a counter when combined with running_sum,
      # so in mode min we can always guarantee this increases
      my_metric = fn _, _ -> -1 end

      ExUnit.CaptureIO.capture_io(fn ->
        state =
          model
          |> Axon.Loop.trainer(
            :binary_cross_entropy,
            Polaris.Optimizers.sgd(learning_rate: initial_lr)
          )
          |> Axon.Loop.metric(my_metric, "counter", :running_sum)
          |> Axon.Loop.reduce_lr_on_plateau("counter", factor: 0.5, mode: :max, patience: 2)
          # TODO: This API needs to change
          |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 7, iterations: 5)

        assert %{step_state: %{optimizer_state: optimizer_state}} = state
        # TODO: This is a strong assumption
        assert %{scale: lr} = elem(optimizer_state, 0)
        assert_all_close(lr, Nx.tensor(-2.5))
      end)
    end
  end

  describe "frozen parameters" do
    test "Axon.ModelState.freeze/2 keeps frozen layers unchanged during trainer/run" do
      model =
        Axon.input("x", shape: {nil, 3})
        |> Axon.dense(4, name: "dense_0")
        |> Axon.layer_norm(name: "norm_0")
        |> Axon.dense(1, name: "dense_1")

      {init_fn, _} = Axon.build(model)
      state0 = init_fn.(Nx.template({1, 3}, :f32), Axon.ModelState.empty())

      frozen =
        Axon.ModelState.freeze(state0, fn
          ["dense_0" | _] -> true
          _ -> false
        end)

      data = [{Nx.tensor([[0.1, 0.2, 0.3]]), Nx.tensor([[1.0]])}]

      %State{step_state: %{model_state: final, optimizer_state: optimizer_state}} =
        model
        |> Loop.trainer(:mean_squared_error, Polaris.Optimizers.adam(learning_rate: 0.1), log: 0)
        |> Loop.run(data, frozen, epochs: 1)

      assert Enum.sort(final.frozen_parameters["dense_0"]) == ["bias", "kernel"]
      refute Map.has_key?(final.frozen_parameters, "dense_1")
      refute Map.has_key?(final.frozen_parameters, "norm_0")

      assert_equal(final.data["dense_0"]["kernel"], frozen.data["dense_0"]["kernel"])
      assert_equal(final.data["dense_0"]["bias"], frozen.data["dense_0"]["bias"])

      refute Nx.to_number(
               Nx.all_close(final.data["dense_1"]["kernel"], frozen.data["dense_1"]["kernel"])
             ) ==
               1

      {_scale, %{mu: mu, nu: nu}} = optimizer_state
      refute Map.has_key?(mu, "dense_0")
      refute Map.has_key?(nu, "dense_0")
      assert Map.has_key?(mu, "dense_1")
      assert Map.has_key?(mu, "norm_0")
    end

    test "train_step init does not allocate Adam state for frozen parameters" do
      model =
        Axon.input("x", shape: {nil, 3})
        |> Axon.dense(4, name: "dense_0")
        |> Axon.dense(1, name: "dense_1")

      {init_fn, _} = Axon.build(model)
      state0 = init_fn.(Nx.template({1, 3}, :f32), Axon.ModelState.empty())

      frozen =
        Axon.ModelState.freeze(state0, fn
          ["dense_0" | _] -> true
          _ -> false
        end)

      {step_init_fn, _} =
        Loop.train_step(model, :mean_squared_error, Polaris.Optimizers.adam(learning_rate: 0.1))

      step_state = step_init_fn.({Nx.tensor([[0.1, 0.2, 0.3]]), Nx.tensor([[1.0]])}, frozen)

      assert Enum.sort(step_state.model_state.frozen_parameters["dense_0"]) == ["bias", "kernel"]

      {_scale, %{mu: mu}} = step_state.optimizer_state
      refute Map.has_key?(mu, "dense_0")
      assert Map.has_key?(mu, "dense_1")
    end
  end
end

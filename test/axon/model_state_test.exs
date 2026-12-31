defmodule Axon.ModelStateTest do
  use ExUnit.Case, async: true

  import Nx.Testing, only: [assert_equal: 2]

  alias Axon.ModelState

  defmodule InDefn do
    import Nx.Defn

    defn empty(), do: Axon.ModelState.empty()

    defn new(data), do: Axon.ModelState.new(data)

    defn update(model_state, parameters), do: Axon.ModelState.update(model_state, parameters)

    defn update(model_state, parameters, state),
      do: Axon.ModelState.update(model_state, parameters, state)

    defn merge(lhs, rhs, fun), do: Axon.ModelState.merge(lhs, rhs, fun)

    defn freeze(model_state), do: Axon.ModelState.freeze(model_state)

    defn freeze(model_state, mask), do: Axon.ModelState.freeze(model_state, mask)

    defn unfreeze(model_state), do: Axon.ModelState.unfreeze(model_state)

    defn unfreeze(model_state, mask), do: Axon.ModelState.unfreeze(model_state, mask)

    defn trainable_parameters(model_state), do: Axon.ModelState.trainable_parameters(model_state)

    defn frozen_parameters(model_state), do: Axon.ModelState.frozen_parameters(model_state)

    defn trainable_state(model_state), do: Axon.ModelState.trainable_state(model_state)

    defn frozen_state(model_state), do: Axon.ModelState.frozen_state(model_state)

    defn tie(model_state, destination, source),
      do: Axon.ModelState.tie(model_state, destination, source)

    defn constrain(model_state, mask, constraint),
      do: Axon.ModelState.constrain(model_state, mask, constraint)

    defn apply_constraints(model_state), do: Axon.ModelState.apply_constraints(model_state)
  end

  describe "constrain/3 and apply_constraints/1" do
    setup do
      model =
        Axon.input("input", shape: {nil, 2})
        |> Axon.dense(4, name: "dense_0")
        |> Axon.dense(4, name: "dense_1")

      {init_fn, _} = Axon.build(model)
      model_state = init_fn.(Nx.template({1, 2}, :f32), ModelState.empty())

      negative = Nx.broadcast(Nx.tensor(-1.0), {2, 4})

      model_state =
        model_state
        |> put_in([Access.key!(:data), "dense_0", "kernel"], negative)
        |> put_in([Access.key!(:data), "dense_1", "kernel"], negative)

      %{model_state: model_state, negative: negative}
    end

    test "new/1 and empty/0 have no constraints" do
      assert %ModelState{constraints: %{}} = ModelState.empty()
      assert %ModelState{constraints: %{}} = ModelState.new(%{"a" => %{"b" => Nx.tensor(1)}})
    end

    test "constrain/3 puts the constraint at the masked paths", %{model_state: model_state} do
      constraint = Axon.Constraints.non_negative()
      mask = &match?([_, "kernel"], &1)

      assert %ModelState{constraints: constraints} =
               constrained = ModelState.constrain(model_state, mask, constraint)

      assert constraints == %{
               "dense_0" => %{"kernel" => constraint},
               "dense_1" => %{"kernel" => constraint}
             }

      assert InDefn.constrain(model_state, mask, constraint).constraints == constraints

      # data is left untouched until constraints are applied
      assert_equal(constrained.data["dense_0"]["kernel"], model_state.data["dense_0"]["kernel"])
    end

    test "constrain/3 composes with existing constraints", %{model_state: model_state} do
      non_negative = Axon.Constraints.non_negative()
      unit_norm = Axon.Constraints.unit_norm()

      constraints =
        model_state
        |> ModelState.constrain(&match?(["dense_0", "kernel"], &1), non_negative)
        |> ModelState.constrain(&match?(["dense_0", "bias"], &1), unit_norm)
        |> Map.fetch!(:constraints)

      assert constraints == %{"dense_0" => %{"kernel" => non_negative, "bias" => unit_norm}}
    end

    test "apply_constraints/1 projects constrained parameters only",
         %{model_state: model_state, negative: negative} do
      constrained =
        ModelState.constrain(
          model_state,
          &match?(["dense_0", "kernel"], &1),
          Axon.Constraints.non_negative()
        )

      applied = ModelState.apply_constraints(constrained)

      assert_equal(applied.data["dense_0"]["kernel"], Nx.broadcast(0.0, {2, 4}))
      assert_equal(applied.data["dense_0"]["bias"], model_state.data["dense_0"]["bias"])
      assert_equal(applied.data["dense_1"]["kernel"], negative)
      assert applied.constraints == constrained.constraints

      assert_equal(
        InDefn.apply_constraints(constrained).data["dense_0"]["kernel"],
        Nx.broadcast(0.0, {2, 4})
      )
    end

    test "apply_constraints/1 skips frozen parameters",
         %{model_state: model_state, negative: negative} do
      applied =
        model_state
        |> ModelState.constrain(&match?([_, "kernel"], &1), Axon.Constraints.non_negative())
        |> ModelState.freeze(&match?(["dense_0" | _], &1))
        |> ModelState.apply_constraints()

      assert_equal(applied.data["dense_0"]["kernel"], negative)
      assert_equal(applied.data["dense_1"]["kernel"], Nx.broadcast(0.0, {2, 4}))
    end

    test "apply_constraints/1 is a no-op without constraints", %{model_state: model_state} do
      assert_equal(ModelState.apply_constraints(model_state), model_state)
    end
  end

  describe "constraints across parameter representations" do
    setup do
      {model, _} = Axon.input("x", shape: {nil, 4, 3}) |> Axon.lstm(2, name: "lstm")
      {init_fn, _} = Axon.build(model)

      %{lstm: init_fn.(Nx.template({1, 4, 3}, :f32), ModelState.empty())}
    end

    test "a partial composite freeze is a no-op without constraints", %{lstm: lstm} do
      frozen = ModelState.freeze(lstm, &(&1 == ["lstm", "bias", "bf"]))
      assert ModelState.apply_constraints(frozen) == frozen
    end

    test "only the unfrozen part of a composite parameter is constrained", %{lstm: lstm} do
      seven = &Nx.broadcast(7.0, Nx.shape(&1))

      result =
        lstm
        |> ModelState.freeze(&(&1 == ["lstm", "bias", "bf"]))
        |> ModelState.constrain(&match?(["lstm", "bias", _], &1), seven)
        |> ModelState.apply_constraints()

      assert_equal(result.data["lstm"]["bias"]["bf"], lstm.data["lstm"]["bias"]["bf"])
      assert_equal(result.data["lstm"]["input_kernel"], lstm.data["lstm"]["input_kernel"])

      for gate <- ["bi", "bg", "bo"] do
        assert_equal(result.data["lstm"]["bias"][gate], Nx.broadcast(7.0, {2}))
      end
    end

    test "new/1 states are constrained and respect freeze and unfreeze" do
      state =
        %{"dense" => %{"w" => Nx.tensor([-1.0]), "v" => Nx.tensor([-2.0])}}
        |> ModelState.new()
        |> ModelState.freeze(&(&1 == ["dense", "w"]))
        |> ModelState.constrain(fn _ -> true end, &Nx.max(&1, 0))

      assert Map.keys(ModelState.trainable_parameters(state)["dense"]) == ["v"]

      state = ModelState.apply_constraints(state)
      assert_equal(state.data["dense"]["w"], Nx.tensor([-1.0]))
      assert_equal(state.data["dense"]["v"], Nx.tensor([0.0]))

      state = state |> ModelState.unfreeze() |> ModelState.apply_constraints()
      assert_equal(state.data["dense"]["w"], Nx.tensor([0.0]))
    end

    test "a constraint does not change the parameter type" do
      state =
        %{"w" => %{"a" => Nx.tensor([1.0], type: :bf16)}}
        |> ModelState.new()
        |> ModelState.constrain(fn _ -> true end, &Nx.as_type(&1, :f64))
        |> ModelState.apply_constraints()

      assert Nx.type(state.data["w"]["a"]) == {:bf, 16}
    end

    test "quantized parameters are left untouched" do
      weight = Axon.Quantization.QTensor.from_tensor(Nx.tensor([[-1.0, 1.0]]))

      state =
        %{"dense" => %{"kernel" => weight}}
        |> ModelState.new()
        |> ModelState.constrain(fn _ -> true end, fn _ -> raise "must not run" end)

      assert ModelState.apply_constraints(state).data == state.data
    end

    test "tied parameters are constrained through their source" do
      {init_fn, _} =
        Axon.input("x") |> Axon.dense(2, name: "a") |> Axon.dense(2, name: "b") |> Axon.build()

      state =
        init_fn.(Nx.template({1, 2}, :f32), ModelState.empty())
        |> ModelState.tie(["b", "kernel"], ["a", "kernel"])
        |> ModelState.constrain(fn _ -> true end, &Nx.broadcast(3.0, Nx.shape(&1)))
        |> ModelState.apply_constraints()

      assert_equal(state.data["a"]["kernel"], Nx.broadcast(3.0, {2, 2}))
      assert %ModelState.SharedParameter{} = state.data["b"]["kernel"]
    end

    test "batch norm state is not constrained" do
      {init_fn, _} = Axon.input("x") |> Axon.batch_norm(name: "bn") |> Axon.build()
      initial = init_fn.(Nx.template({2, 4}, :f32), ModelState.empty())

      result =
        initial
        |> ModelState.constrain(fn _ -> true end, &Nx.add(&1, 42))
        |> ModelState.apply_constraints()

      for name <- ["mean", "var"] do
        assert_equal(result.data["bn"][name], initial.data["bn"][name])
      end

      assert_equal(result.data["bn"]["gamma"], Nx.add(initial.data["bn"]["gamma"], 42))
    end
  end

  describe "tie/4" do
    test "creates shared parameter at destination path" do
      model =
        Axon.input("input", shape: {nil, 2})
        |> Axon.dense(4, name: "dense_0")
        |> Axon.dense(4, name: "dense_1")

      {init_fn, _} = Axon.build(model)
      model_state = init_fn.(Nx.template({1, 2}, :f32), ModelState.empty())

      tied = ModelState.tie(model_state, ["dense_1", "kernel"], ["dense_0", "kernel"])

      assert %Axon.ModelState.SharedParameter{path: ["dense_0", "kernel"], transform: nil} =
               tied.data["dense_1"]["kernel"]
    end

    test "stores transform function" do
      model =
        Axon.input("input", shape: {nil, 2})
        |> Axon.dense(4, name: "dense_0")
        |> Axon.dense(4, name: "dense_1")

      {init_fn, _} = Axon.build(model)
      model_state = init_fn.(Nx.template({1, 2}, :f32), ModelState.empty())

      tied =
        ModelState.tie(
          model_state,
          ["dense_1", "kernel"],
          ["dense_0", "kernel"],
          transform: &Nx.transpose/1
        )

      assert %Axon.ModelState.SharedParameter{transform: transform} =
               tied.data["dense_1"]["kernel"]

      assert is_function(transform, 1)
    end
  end

  describe "trainable_parameters/1 with tied weights" do
    test "excludes tied parameters" do
      model =
        Axon.input("input", shape: {nil, 2})
        |> Axon.dense(4, name: "dense_0")
        |> Axon.dense(4, name: "dense_1")

      {init_fn, _} = Axon.build(model)
      model_state = init_fn.(Nx.template({1, 2}, :f32), ModelState.empty())

      # Before tying, both layers have kernel in trainable params
      trainable_before = ModelState.trainable_parameters(model_state)
      assert Map.has_key?(trainable_before["dense_0"], "kernel")
      assert Map.has_key?(trainable_before["dense_1"], "kernel")

      # After tying, dense_1 kernel should be excluded
      tied = ModelState.tie(model_state, ["dense_1", "kernel"], ["dense_0", "kernel"])
      trainable_after = ModelState.trainable_parameters(tied)

      assert Map.has_key?(trainable_after["dense_0"], "kernel")
      refute Map.has_key?(trainable_after["dense_1"], "kernel")
      assert Map.has_key?(trainable_after["dense_1"], "bias")
    end

    test "excludes layer when all parameters are tied" do
      model =
        Axon.input("input", shape: {nil, 2})
        |> Axon.dense(4, name: "dense_0", use_bias: false)
        |> Axon.dense(4, name: "dense_1", use_bias: false)

      {init_fn, _} = Axon.build(model)
      model_state = init_fn.(Nx.template({1, 2}, :f32), ModelState.empty())

      tied = ModelState.tie(model_state, ["dense_1", "kernel"], ["dense_0", "kernel"])
      trainable = ModelState.trainable_parameters(tied)

      assert Map.has_key?(trainable, "dense_0")
      refute Map.has_key?(trainable, "dense_1")
    end
  end

  describe "inside defn" do
    setup do
      model =
        Axon.input("input", shape: {nil, 2})
        |> Axon.dense(4, name: "dense_0")
        |> Axon.batch_norm(name: "batch_norm_0")

      {init_fn, _} = Axon.build(model, mode: :train)
      model_state = init_fn.(Nx.template({1, 2}, :f32), ModelState.empty())

      %{model_state: model_state}
    end

    test "empty/0 and new/1" do
      assert %ModelState{data: %{}, parameters: %{}} = InDefn.empty()

      data = %{"dense_0" => %{"kernel" => Nx.iota({2, 2}, type: :f32)}}
      assert %ModelState{data: %{"dense_0" => %{"kernel" => kernel}}} = InDefn.new(data)
      assert_equal(kernel, Nx.iota({2, 2}, type: :f32))
    end

    test "trainable_parameters/1 and frozen_parameters/1", %{model_state: model_state} do
      assert_equal(
        InDefn.trainable_parameters(model_state),
        ModelState.trainable_parameters(model_state)
      )

      frozen = ModelState.freeze(model_state, &match?(["dense_0", _], &1))

      assert_equal(InDefn.trainable_parameters(frozen), ModelState.trainable_parameters(frozen))
      assert_equal(InDefn.frozen_parameters(frozen), ModelState.frozen_parameters(frozen))
    end

    test "trainable_state/1 and frozen_state/1", %{model_state: model_state} do
      assert_equal(InDefn.trainable_state(model_state), ModelState.trainable_state(model_state))
      assert_equal(InDefn.frozen_state(model_state), ModelState.frozen_state(model_state))
    end

    test "freeze/1,2 and unfreeze/1,2", %{model_state: model_state} do
      assert InDefn.freeze(model_state).frozen_parameters ==
               ModelState.freeze(model_state).frozen_parameters

      mask = &match?(["dense_0", _], &1)

      frozen = InDefn.freeze(model_state, mask)
      assert frozen.frozen_parameters == ModelState.freeze(model_state, mask).frozen_parameters

      assert InDefn.unfreeze(frozen).frozen_parameters ==
               ModelState.unfreeze(frozen).frozen_parameters

      assert InDefn.unfreeze(frozen, mask).frozen_parameters ==
               ModelState.unfreeze(frozen, mask).frozen_parameters
    end

    test "update/2,3", %{model_state: model_state} do
      parameters =
        model_state
        |> ModelState.trainable_parameters()
        |> deep_map(&Nx.add(&1, 1))

      state = deep_map(ModelState.trainable_state(model_state), &Nx.add(&1, 1))

      assert_equal(
        InDefn.update(model_state, parameters),
        ModelState.update(model_state, parameters)
      )

      assert_equal(
        InDefn.update(model_state, parameters, state),
        ModelState.update(model_state, parameters, state)
      )
    end

    test "merge/3", %{model_state: model_state} do
      fun = fn _key, lhs, rhs -> Nx.add(lhs, rhs) end

      assert_equal(
        InDefn.merge(model_state, model_state, fun),
        ModelState.merge(model_state, model_state, fun)
      )
    end

    test "tie/3", %{model_state: model_state} do
      tied = InDefn.tie(model_state, ["batch_norm_0", "gamma"], ["dense_0", "bias"])

      assert %Axon.ModelState.SharedParameter{path: ["dense_0", "bias"]} =
               tied.data["batch_norm_0"]["gamma"]
    end
  end

  defp deep_map(%Nx.Tensor{} = tensor, fun), do: fun.(tensor)

  defp deep_map(map, fun) when is_map(map) do
    Map.new(map, fn {k, v} -> {k, deep_map(v, fun)} end)
  end
end

defmodule Axon.ModelState do
  @moduledoc """
  Model State Data Structure.

  This data structure represents all the state needed for
  a model to perform inference.

  Most functions in this module are defined as transforms, which
  means they can be called from within `defn`.
  """
  import Nx.Defn, only: [deftransform: 1, deftransform: 2]

  @derive {
    Nx.Container,
    keep: [:parameters, :state, :frozen_parameters, :constraints], containers: [:data]
  }
  defstruct [:data, :parameters, :state, :frozen_parameters, constraints: %{}]

  alias __MODULE__

  @doc """
  Updates the given model state.
  """
  deftransform update(
                 %ModelState{
                   state: state,
                   frozen_parameters: frozen
                 } = model_state,
                 updated_parameters,
                 updated_state \\ %{}
               ) do
    updated_state =
      state
      |> tree_diff(frozen)
      |> then(&tree_get(updated_state, &1))

    update_in(model_state, [Access.key!(:data)], fn data ->
      data
      |> tree_merge(updated_parameters, fn _, _, v -> v end)
      |> tree_merge(updated_state, fn _, _, v -> v end)
    end)
  end

  @doc """
  Merges 2 states with function.
  """
  # TODO: Don't assume these have the same shapes
  deftransform merge(%ModelState{} = lhs, %ModelState{data: rhs_data}, fun)
               when is_function(fun, 3) do
    update_in(lhs, [Access.key!(:data)], fn data ->
      tree_merge(data, rhs_data, fun)
    end)
  end

  # TODO: Mask syntax with strings?

  @doc """
  Freezes parameters and state in the given model state
  using the given mask.

  The mask is an arity 1 function which takes the access path to the
  leaf parameter and returns `true` if the parameter should be frozen
  or `false` otherwise. With this, you can construct flexible masking
  policies:

      fn
        ["dense_" <> n, "kernel"] -> String.to_integer(n) < 3
        _ -> false
      end

  The default mask returns `true` for all paths, and is equivalent to
  freezing the entire model.
  """
  deftransform freeze(%ModelState{data: data} = model_state, mask \\ fn _ -> true end) do
    frozen_paths =
      data
      |> get_paths()
      |> Enum.filter(mask)

    case frozen_paths do
      [] ->
        model_state

      [_ | _] = paths ->
        frozen =
          Enum.reduce(paths, %{}, fn path, acc ->
            [root | rest] = Enum.reverse(path)
            nested_put(acc, Enum.reverse(rest), root)
          end)

        %{model_state | frozen_parameters: frozen}
    end
  end

  @doc """
  Unfreezes parameters and state in the given model state
  using the given mask.

  The mask is an arity 1 function which takes the access path to the
  leaf parameter and returns `true` if the parameter should be unfrozen
  or `false` otherwise. With this, you can construct flexible masking
  policies:

      fn
        ["dense_" <> n, "kernel"] -> n < 3
        _ -> false
      end

  The default mask returns `true` for all paths, and is equivalent to
  unfreezing the entire model.
  """
  deftransform unfreeze(
                 %ModelState{data: data, frozen_parameters: frozen} = model_state,
                 mask \\ fn _ -> true end
               ) do
    unfrozen_paths =
      data
      |> get_paths()
      |> Enum.filter(mask)

    case unfrozen_paths do
      [] ->
        model_state

      [_ | _] = paths ->
        unfrozen =
          Enum.reduce(paths, %{}, fn path, acc ->
            [root | rest] = Enum.reverse(path)
            nested_put(acc, Enum.reverse(rest), root)
          end)

        %{model_state | frozen_parameters: tree_diff(frozen, unfrozen)}
    end
  end

  @doc """
  Constrains parameters in the given model state using the given mask.

  The mask is an arity 1 function which takes the access path to the
  leaf parameter and returns `true` if `constraint` should be applied
  to it or `false` otherwise. `constraint` is an arity 1 function which
  receives a parameter tensor and returns the projected tensor, such as
  the functions in `Axon.Constraints`:

      Axon.ModelState.constrain(
        model_state,
        &match?([_, "kernel"], &1),
        Axon.Constraints.max_norm(max: 2.0)
      )

  Constraints are applied by `apply_constraints/1`, which
  `Axon.Loop.train_step/4` calls after every optimizer update. Only
  trainable, non-frozen parameters are constrained.

  Constraints are stored as functions in the model state metadata, so
  they are serialized along with the model state and can only be
  deserialized when the module defining the constraint is available.
  """
  deftransform constrain(
                 %ModelState{data: data, constraints: constraints} = model_state,
                 mask,
                 constraint
               )
               when is_function(mask, 1) and is_function(constraint, 1) do
    constraints =
      data
      |> get_paths()
      |> Enum.filter(mask)
      |> Enum.reduce(constraints, &put_path(&2, &1, constraint))

    %{model_state | constraints: constraints}
  end

  @doc """
  Applies the constraints in the given model state to its
  trainable parameters.

  Parameters without a constraint, frozen parameters, and state
  are left untouched.
  """
  deftransform apply_constraints(
                 %ModelState{
                   data: data,
                   parameters: parameters,
                   frozen_parameters: frozen,
                   constraints: constraints
                 } = model_state
               ) do
    active =
      parameters
      |> tree_diff(frozen)
      |> then(&tree_get(constraints, &1))

    %{model_state | data: constrain_tree(data, active)}
  end

  @doc """
  Returns the trainable parameters in the given model state.
  """
  deftransform trainable_parameters(%ModelState{
                 data: data,
                 parameters: parameters,
                 frozen_parameters: frozen
               }) do
    parameters
    |> align_parameter_access(data)
    |> tree_diff(align_parameter_access(frozen || %{}, data))
    |> then(&tree_get(data, &1))
  end

  @doc """
  Returns the frozen parameters in the given model state.
  """
  deftransform frozen_parameters(%ModelState{data: data, state: state, frozen_parameters: frozen}) do
    frozen
    |> tree_diff(state)
    |> then(&tree_get(data, &1))
  end

  @doc """
  Returns the trainable state in the given model state.
  """
  deftransform trainable_state(%ModelState{data: data, state: state, frozen_parameters: frozen}) do
    state
    |> tree_diff(frozen)
    |> then(&tree_get(data, &1))
  end

  @doc """
  Returns the frozen state in the given model state.
  """
  deftransform frozen_state(%ModelState{
                 data: data,
                 parameters: parameters,
                 frozen_parameters: frozen
               }) do
    frozen
    |> tree_diff(parameters)
    |> then(&tree_get(data, &1))
  end

  @doc """
  Returns an empty model state.
  """
  deftransform empty() do
    new(%{})
  end

  @doc """
  Returns a new model state struct from the given parameter
  map.
  """
  deftransform new(data)

  deftransform new(%Axon.ModelState{} = model_state), do: model_state

  deftransform new(data) when is_map(data) do
    %Axon.ModelState{
      data: data,
      parameters: transform_to_parameters(data),
      state: %{},
      frozen_parameters: %{},
      constraints: %{}
    }
  end

  @doc """
  Ties a parameter to another parameter, enabling weight sharing.

  The destination parameter will reference the source parameter's tensor,
  optionally applying a transformation. Both `destination` and `source`
  are access paths (lists of strings) into the model state data.

  ## Options

    * `:transform` - a function to transform the source tensor before
      use at the destination. For example, `&Nx.transpose/1` for tying
      an embedding layer to an output projection.

  ## Examples

      # Tie output projection to embedding weights (transposed)
      model_state = Axon.ModelState.tie(
        model_state,
        ["output", "kernel"],
        ["embed", "kernel"],
        transform: &Nx.transpose/1
      )

  """
  deftransform tie(model_state, destination, source, opts \\ []) do
    update_in(model_state, [Access.key!(:data)], fn data ->
      shared = Axon.ModelState.SharedParameter.new(source, opts)
      [key | rest] = Enum.reverse(destination)

      shared =
        Enum.reduce(rest, %{key => shared}, fn next, acc ->
          %{next => acc}
        end)

      deep_merge(data, shared)
    end)
  end

  defp deep_merge(left, right) do
    Map.merge(left, right, fn
      _key, left_val, right_val when is_map(left_val) and is_map(right_val) ->
        deep_merge(left_val, right_val)

      _key, _left_val, right_val ->
        right_val
    end)
  end

  defp transform_to_parameters(%Nx.Tensor{}), do: nil

  defp transform_to_parameters(map) when is_map(map) do
    map
    |> Enum.map(fn {k, v} -> {k, transform_to_parameters(v)} end)
    |> Enum.into(%{})
  end

  defp transform_to_parameters(list) when is_list(list) do
    Enum.map(list, &transform_to_parameters/1)
  end

  defp transform_to_parameters(value), do: value

  # Helpers

  defp get_paths(map) do
    Enum.flat_map(map, fn {key, value} ->
      traverse(value, [key])
    end)
  end

  defp traverse(%Nx.Tensor{}, acc), do: [Enum.reverse(acc)]

  defp traverse(%Axon.Quantization.QTensor{}, acc), do: [Enum.reverse(acc)]

  defp traverse(map, acc) do
    Enum.flat_map(map, fn {k, value} ->
      traverse(value, [k | acc])
    end)
  end

  defp put_path(map, [key], value), do: Map.put(map, key, value)

  defp put_path(map, [key | rest], value) do
    Map.update(map, key, put_path(%{}, rest, value), &put_path(&1, rest, value))
  end

  defp constrain_tree(data, constraints) do
    Enum.reduce(constraints, data, fn
      {key, fun}, acc when is_function(fun, 1) ->
        case acc do
          %{^key => %Nx.Tensor{} = tensor} -> Map.put(acc, key, fun.(tensor))
          %{} -> acc
        end

      {key, inner}, acc when is_map(inner) ->
        case acc do
          %{^key => %{} = nested} when not is_struct(nested) ->
            Map.put(acc, key, constrain_tree(nested, inner))

          %{} ->
            acc
        end
    end)
  end

  defp nested_put(acc, [key], value) do
    Map.update(acc, key, [value], fn values -> [value | values] end)
  end

  defp nested_put(acc, [key | rest], value) do
    inner = nested_put(%{}, rest, value)
    Map.update(acc, key, inner, &nested_put(&1, rest, value))
  end

  defp tree_get(data, access) when is_list(access) do
    Enum.reduce(access, %{}, fn key, acc ->
      case data do
        %{^key => %Axon.ModelState.SharedParameter{}} ->
          acc

        %{^key => val} ->
          Map.put(acc, key, val)

        %{} ->
          acc
      end
    end)
  end

  defp tree_get(data, access) when is_map(access) do
    Enum.reduce(access, %{}, fn {key, value}, acc ->
      case data do
        %{^key => %Axon.ModelState.SharedParameter{}} ->
          # Skip shared parameters - they reference another parameter
          acc

        # An expanded composite parameter can have a tensor sibling at this level.
        %{^key => val} when is_struct(val) and value == [] ->
          Map.put(acc, key, val)

        %{^key => val} ->
          tree = tree_get(val, value)
          if map_size(tree) == 0, do: acc, else: Map.put(acc, key, tree)

        %{} ->
          acc
      end
    end)
  end

  # Graph metadata stores composite parameters as name lists, while
  # `freeze/2` nests maps down to leaf tensors. Align both trees to the
  # data shape so `tree_diff/2` can subtract partial composite freezes.
  defp align_parameter_access(access, data) when is_map(access) and is_map(data) do
    if is_struct(data) do
      access
    else
      Map.new(access, fn {key, value} ->
        {key, align_parameter_access(value, Map.get(data, key))}
      end)
    end
  end

  defp align_parameter_access(names, data) when is_list(names) do
    if composite_data?(data) do
      Map.new(names, fn name ->
        {name, freeze_all_access(Map.get(data, name))}
      end)
    else
      names
    end
  end

  defp align_parameter_access(access, _data), do: access

  defp freeze_all_access(%{} = data) when not is_struct(data) do
    if composite_data?(data) do
      Map.new(data, fn {key, value} -> {key, freeze_all_access(value)} end)
    else
      Map.keys(data)
    end
  end

  defp freeze_all_access(_data), do: []

  defp composite_data?(%{} = data) when not is_struct(data) do
    Enum.any?(Map.values(data), &composite_value?/1)
  end

  defp composite_data?(_), do: false

  defp composite_value?(%Nx.Tensor{}), do: false
  defp composite_value?(%Axon.Quantization.QTensor{}), do: false
  defp composite_value?(%Axon.ModelState.SharedParameter{}), do: false
  defp composite_value?(%{} = nested) when not is_struct(nested), do: true
  defp composite_value?(_), do: false

  defp tree_diff(lhs, rhs) do
    Enum.reduce(lhs, %{}, fn {key, val_lhs}, acc ->
      case Map.get(rhs, key) do
        nil ->
          Map.put(acc, key, val_lhs)

        val_rhs when is_map(val_lhs) and is_map(val_rhs) ->
          updated_val = tree_diff(val_lhs, val_rhs)
          if Map.keys(updated_val) == [], do: acc, else: Map.put(acc, key, updated_val)

        val_rhs ->
          new_val = val_lhs -- val_rhs
          if new_val == [], do: acc, else: Map.put(acc, key, new_val)
      end
    end)
  end

  defp tree_merge(lhs, rhs, fun) do
    Enum.reduce(lhs, %{}, fn {key, val_lhs}, acc ->
      case Map.get(rhs, key) do
        nil ->
          Map.put(acc, key, val_lhs)

        %Nx.Tensor{} = val_rhs ->
          new_val = fun.(key, val_lhs, val_rhs)
          Map.put(acc, key, new_val)

        %Axon.Quantization.QTensor{} = val_rhs ->
          new_val = fun.(key, val_lhs, val_rhs)
          Map.put(acc, key, new_val)

        val_rhs when is_map(val_lhs) and is_map(val_rhs) ->
          updated_val = tree_merge(val_lhs, val_rhs, fun)
          Map.put(acc, key, updated_val)

        val_rhs ->
          new_val = fun.(key, val_lhs, val_rhs)
          Map.put(acc, key, new_val)
      end
    end)
  end

  defimpl Inspect do
    import Inspect.Algebra

    def inspect(%Axon.ModelState{data: params} = model_state, opts) do
      {total_parameter_count, total_parameter_size} = get_param_info(params)

      {trainable_parameter_count, trainable_parameter_size} =
        get_param_info(Axon.ModelState.trainable_parameters(model_state))

      {trainable_state_count, trainable_state_size} =
        get_param_info(Axon.ModelState.trainable_state(model_state))

      inner =
        concat([
          line(),
          "Parameters: #{total_parameter_count} (#{helpful_size(total_parameter_size)})",
          line(),
          "Trainable Parameters: #{trainable_parameter_count} (#{helpful_size(trainable_parameter_size)})",
          line(),
          "Trainable State: #{trainable_state_count}, (#{helpful_size(trainable_state_size)})"
        ])

      force_unfit(
        concat([
          color("#Axon.ModelState<", :map, opts),
          nest(inner, 2),
          line(),
          color(">", :map, opts)
        ])
      )
    end

    defp get_param_info(params) do
      Enum.reduce(params, {0, 0}, fn
        {_, %Nx.Tensor{} = tensor}, {count, size} ->
          {count + Nx.size(tensor), size + Nx.byte_size(tensor)}

        {_, %Axon.Quantization.QTensor{value: value, scale: scale, zero_point: zero}},
        {count, size} ->
          {count + Nx.size(value) + Nx.size(scale) + Nx.size(zero),
           size + Nx.byte_size(value) + Nx.byte_size(scale) + Nx.byte_size(zero)}

        {_, map}, {count, size} ->
          {inner_count, inner_size} = get_param_info(map)
          {count + inner_count, size + inner_size}
      end)
    end

    defp helpful_size(n) when n < 1_000, do: "#{n} B"

    defp helpful_size(n) when n >= 1_000 and n < 1_000_000,
      do: "#{:io_lib.format(~c"~.2f KB", [n / 1_000])}"

    defp helpful_size(n) when n >= 1_000_000 and n < 1_000_000_000,
      do: "#{:io_lib.format(~c"~.2f MB", [n / 1_000_000])}"

    defp helpful_size(n) when n >= 1_000_000_000 and n < 1_000_000_000_000,
      do: "#{:io_lib.format(~c"~.2f GB", [n / 1_000_000_000])}"
  end
end

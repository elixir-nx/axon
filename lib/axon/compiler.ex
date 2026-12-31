defmodule Axon.CompileError do
  defexception [:exception, :name, :mfa, :layer_stacktrace, :compile_stacktrace]

  def message(exception) do
    {module, fun, arity} = exception.mfa
    formatted_mfa = Exception.format_mfa(module, fun, arity)
    formatted_msg = Exception.format(:error, exception.exception, exception.compile_stacktrace)

    layer_info =
      if exception.layer_stacktrace != [] do
        """

        The layer was defined at:

        #{Exception.format_stacktrace(exception.layer_stacktrace)}
        """
      else
        """

        (pass debug: true to build/compile to see where the layer was defined)

        """
      end

    """
    exception found when compiling layer #{formatted_mfa} named #{exception.name}:

        #{indent(formatted_msg)}\

    #{layer_info}\

    Compiling of the model was initiated at:
    """
  end

  defp indent(msg), do: String.replace(msg, "\n", "\n    ")
end

defmodule Axon.Compiler do
  @moduledoc false
  require Logger

  alias Axon.StatefulOutput

  ## Init JIT Compilation

  @doc false
  def build(%Axon{output: id, nodes: nodes}, opts) do
    debug? = Keyword.get(opts, :debug, false)
    raise_on_none? = Keyword.get(opts, :raise_on_none, true)
    mode = Keyword.get(opts, :mode, :inference)
    seed = Keyword.get_lazy(opts, :seed, fn -> :erlang.system_time() end)
    print_values = Keyword.get(opts, :print_values, false)
    global_layer_options = Keyword.get(opts, :global_layer_options, [])
    validate_inputs? = Keyword.get(opts, :validate_inputs, true)

    config = %{
      mode: mode,
      debug?: debug?,
      global_layer_options: global_layer_options,
      print_values: print_values,
      validate_inputs?: validate_inputs?
    }

    {time, {root_id, {cache, _op_counts, _block_cache, model_state_meta}}} =
      :timer.tc(fn ->
        to_model_funs(
          id,
          nodes,
          {%{}, %{}, %{},
           %{parameters: %{}, state: %{}, frozen_parameters: %{}, key_data: [], constraints: %{}}},
          config
        )
      end)

    if debug? do
      Logger.debug("Axon finished graph traversal in #{us_to_ms(time)}ms")
    end

    predict_cache =
      Map.new(cache, fn {_, {int_id, %{predict: predict}}} -> {int_id, %{predict: predict}} end)

    predict_fun = fn params, inputs ->
      # TODO: Legacy parameter map support. Remove on v1.0
      inference_params =
        case params do
          %Axon.ModelState{data: params} ->
            params

          params ->
            Logger.warning(
              "Passing a parameter map to Axon's inference methods is deprecated. Use %Axon.ModelState{} instead."
            )

            params
        end

      {:current_stacktrace, [_process_info, _fn | stacktrace]} =
        Process.info(self(), :current_stacktrace)

      {time, result} =
        :timer.tc(fn ->
          case mode do
            :train ->
              {pred_expr, {state_expr, _}} =
                predict_cache[root_id][:predict].(
                  inference_params,
                  inputs,
                  %{},
                  predict_cache,
                  %{},
                  stacktrace
                )

              %{prediction: pred_expr, state: state_expr}

            :inference ->
              {pred_expr, _} =
                predict_cache[root_id][:predict].(
                  inference_params,
                  inputs,
                  %{},
                  predict_cache,
                  %{},
                  stacktrace
                )

              pred_expr
          end
        end)

      if debug? do
        Logger.debug("Axon finished predict expression generation in #{us_to_ms(time)}ms")
      end

      with %Axon.None{} <- result do
        if raise_on_none? do
          raise ArgumentError,
                "the compiled model will always result in %Axon.None{}." <>
                  " This most likely means you specified optional output and " <>
                  " did not handle the case when it is missing"
        end
      end

      result
    end

    init_cache = Map.new(cache, fn {_, {int_id, funs}} -> {int_id, funs} end)

    init_fun = fn template, init_state ->
      init_model_state =
        case init_state do
          %Axon.ModelState{} = model_state ->
            model_state

          %{} = init_params ->
            Logger.warning(
              "passing parameter map to initialization is deprecated, use %Axon.ModelState{} instead"
            )

            parameters = %{}

            %Axon.ModelState{
              data: init_params,
              parameters: parameters,
              state: %{},
              frozen_parameters: %{},
              constraints: %{}
            }
        end

      {:current_stacktrace, [_process_info, _fn | stacktrace]} =
        Process.info(self(), :current_stacktrace)

      {time, params} =
        :timer.tc(fn ->
          param_keys = get_keys(model_state_meta.key_data, seed)

          {_, {params, _}} =
            init_cache[root_id][:init].(template, init_cache, %{}, stacktrace, param_keys)

          params
        end)

      initialized = normalize_blocks(params, model_state_meta)
      log_initialized_parameters(initialized.data, init_model_state.data)
      out = merge_model_state!(initialized, init_model_state)

      if debug? do
        Logger.debug("Axon finished init expression generation in #{us_to_ms(time)}ms")
      end

      out
    end

    {init_fun, predict_fun}
  end

  defp get_keys(ids_and_data, seed) do
    {ids, data} = Enum.unzip(ids_and_data)
    data = List.flatten(data)

    case ids do
      [] ->
        %{}

      [_ | _] = ids ->
        key = Nx.Random.key(seed)

        keys_tensor =
          data
          |> Nx.tensor(type: :u32)
          |> then(&Nx.Random.fold_in(key, &1))

        {keys, _} =
          Enum.reduce(ids, {%{}, 0}, fn {layer_id, param}, {acc, i} ->
            {{root_name, keys}, i} = recur_slice_keys(keys_tensor, param, i)

            layer_keys =
              Map.update(acc, layer_id, %{root_name => keys}, &Map.put(&1, root_name, keys))

            {layer_keys, i}
          end)

        keys
    end
  end

  defp get_node_keys(id, parent_name, params, keys) do
    Enum.reduce(params, keys, fn param, keys ->
      case get_param_data(parent_name, param) do
        nil -> keys
        {param_name, data} -> [{{id, param_name}, data} | keys]
      end
    end)
  end

  defp get_param_data(parent_name, param) do
    case param do
      %Axon.Parameter{name: param_name, type: :map, children: inner_params} ->
        parent_name = parent_name <> "." <> param_name

        {inner_names, inner_data} =
          Enum.map(inner_params, &get_param_data(parent_name, &1))
          |> Enum.reject(&(&1 == nil))
          |> Enum.unzip()

        case inner_data do
          [] ->
            nil

          [_ | _] ->
            {{param_name, inner_names}, inner_data}
        end

      %Axon.Parameter{name: param_name, initializer: fun} ->
        {:arity, arity} = Function.info(fun, :arity)

        cond do
          arity == 2 ->
            nil

          arity == 3 ->
            <<data::unsigned-size(32), _rest::binary>> =
              :erlang.md5(parent_name <> "." <> param_name)

            {param_name, [data]}

          true ->
            raise ArgumentError, "bad initializer arity"
        end
    end
  end

  defp recur_slice_keys(keys_tensor, param, i) do
    case param do
      {composite_param_name, children} ->
        {subkeys, i} =
          Enum.reduce(children, {%{}, i}, fn child_param, {acc, i} ->
            {{root_name, keys}, i} = recur_slice_keys(keys_tensor, child_param, i)
            {Map.put(acc, root_name, keys), i}
          end)

        {{composite_param_name, subkeys}, i}

      param_name when is_binary(param_name) ->
        key = keys_tensor[i]
        {{param_name, key}, i + 1}
    end
  end

  defp log_initialized_parameters(_data, init_data) when init_data == %{}, do: :ok

  defp log_initialized_parameters(data, init_data) do
    if :logger.allow(:debug, __MODULE__) and
         Logger.compare_levels(:debug, Logger.get_process_level(self()) || :all) != :lt do
      log_paths(
        :debug,
        "Missing parameters or state entries were initialized from scratch",
        missing_paths(data, init_data, [])
      )
    end
  end

  # Leaves in `data` (the freshly initialized state) that have no
  # counterpart in `init_data`. Paths are accumulated in reverse.
  defp missing_paths(data, init_data, path) do
    Enum.flat_map(data, fn
      {key, %{} = nested} when not is_struct(nested) ->
        case init_data do
          %{^key => %{} = init_nested} when not is_struct(init_nested) ->
            missing_paths(nested, init_nested, [key | path])

          %{^key => _} ->
            []

          _ ->
            missing_paths(nested, %{}, [key | path])
        end

      {key, _leaf} ->
        if Map.has_key?(init_data, key), do: [], else: [[key | path]]
    end)
  end

  defp log_paths(_level, _message, []), do: :ok

  defp log_paths(level, message, paths) do
    prefix = "[#{length(paths)} total] #{message}: "
    # Keep complete paths together and leave room for the message prefix.
    limit = Application.get_env(:logger, :truncate, :infinity)
    prefix_size = byte_size(prefix)

    last =
      paths
      |> Enum.map(&format_path/1)
      |> Enum.sort()
      |> Enum.reduce("", fn
        path, "" ->
          path

        path, chunk
        when limit == :infinity or prefix_size + byte_size(chunk) + 2 + byte_size(path) <= limit ->
          chunk <> ", " <> path

        path, chunk ->
          Logger.log(level, prefix <> chunk)
          path
      end)

    Logger.log(level, prefix <> last)
  end

  defp format_path(reversed) do
    path = Enum.reverse(reversed)

    if Enum.all?(path, &is_binary/1) do
      inspect(Enum.join(path, "."))
    else
      inspect(path, charlists: :as_lists)
    end
  end

  defp merge_model_state!(%Axon.ModelState{} = state, %Axon.ModelState{} = init_state) do
    {data, unexpected} = merge_params!(state.data, init_state.data, [])

    log_paths(
      :warning,
      "Unexpected keys in the initial model state were ignored",
      unexpected
    )

    %{
      state
      | data: data,
        frozen_parameters:
          merge_frozen_parameters(
            state.frozen_parameters,
            init_state.frozen_parameters,
            state.data
          ),
        constraints:
          Axon.ModelState.merge_constraints(
            state.constraints,
            init_state.constraints,
            state.data
          )
    }
  end

  # Union graph-level `frozen:` flags with `Axon.ModelState.freeze/2`.
  # Graph metadata stores lists of parameter names; `freeze/2` may nest
  # maps for composite parameters (LSTM kernels) and blocks.
  defp merge_frozen_parameters(graph_frozen, init_frozen, data) do
    data = data || %{}

    graph_frozen
    |> normalize_frozen()
    |> union_frozen(normalize_frozen(init_frozen), data)
    |> valid_frozen_parameters(data)
  end

  defp normalize_frozen(nil), do: %{}
  defp normalize_frozen(%{} = frozen) when not is_struct(frozen), do: frozen
  defp normalize_frozen(_), do: %{}

  defp union_frozen(left, right, data) when is_map(left) and is_map(right) do
    Map.merge(left, right, fn key, left_val, right_val ->
      union_frozen(left_val, right_val, nested_data(data, key))
    end)
  end

  defp union_frozen(left, right, _data) when is_list(left) and is_list(right) do
    Enum.uniq(left ++ right)
  end

  # Keep nested freeze maps exact: expand graph-style name lists against
  # composite `data` instead of collapsing map keys into the list. Leaf
  # parents stay lists, where map keys are parameter names. If `data` is
  # missing or not a plain map, drop the mixed subtree instead of recursing
  # on an unexpanded list.
  defp union_frozen(left, right, data)
       when is_list(left) and is_map(right) and not is_struct(right) and is_map(data) and
              not is_struct(data) do
    if composite_data?(data) do
      union_frozen(expand_frozen_list(left, data), right, data)
    else
      Enum.uniq(left ++ Map.keys(right))
    end
  end

  defp union_frozen(left, right, data)
       when is_map(left) and not is_struct(left) and is_list(right) and is_map(data) and
              not is_struct(data) do
    union_frozen(right, left, data)
  end

  defp union_frozen(left, right, _data)
       when (is_list(left) and is_map(right)) or (is_map(left) and is_list(right)) do
    %{}
  end

  defp union_frozen(left, _right, _data) when is_list(left) or is_map(left), do: left
  defp union_frozen(_left, right, _data), do: right

  defp expand_frozen_list(names, data)
       when is_list(names) and is_map(data) and not is_struct(data) do
    Enum.reduce(names, %{}, fn name, acc ->
      case Map.fetch(data, name) do
        {:ok, nested} -> Map.put(acc, name, freeze_subtree(nested))
        :error -> acc
      end
    end)
  end

  defp expand_frozen_list(_names, _data), do: %{}

  defp freeze_subtree(%{} = map) when not is_struct(map) do
    if Enum.all?(Map.values(map), &leaf_parameter?/1) do
      Map.keys(map)
    else
      Map.new(map, fn {key, value} -> {key, freeze_subtree(value)} end)
    end
  end

  defp freeze_subtree(_leaf), do: []

  defp leaf_parameter?(%Nx.Tensor{}), do: true
  defp leaf_parameter?(%Axon.Quantization.QTensor{}), do: true
  defp leaf_parameter?(%Axon.ModelState.SharedParameter{}), do: true
  defp leaf_parameter?(_), do: false

  defp composite_data?(%{} = data) when not is_struct(data) do
    Enum.any?(Map.values(data), fn
      %{} = nested -> not leaf_parameter?(nested)
      _ -> false
    end)
  end

  defp nested_data(%{} = data, key) when not is_struct(data), do: Map.get(data, key)
  defp nested_data(_data, _key), do: nil

  defp valid_frozen_parameters(frozen, data) when is_map(frozen) and is_map(data) do
    Enum.reduce(frozen, %{}, fn {key, value}, acc ->
      case data do
        %{^key => nested} ->
          case valid_frozen_value(value, nested) do
            :drop -> acc
            kept -> Map.put(acc, key, kept)
          end

        _ ->
          Logger.warning("found unexpected key in the frozen parameters map: #{inspect(key)}")
          acc
      end
    end)
  end

  defp valid_frozen_parameters(_frozen, _data), do: %{}

  defp valid_frozen_value([], nested) when is_struct(nested), do: []

  defp valid_frozen_value(names, nested) when is_list(names) and is_map(nested) do
    kept = Enum.filter(names, &Map.has_key?(nested, &1))
    if kept == [], do: :drop, else: kept
  end

  defp valid_frozen_value(%{} = nested_frozen, %{} = nested_data)
       when not is_struct(nested_frozen) and not is_struct(nested_data) do
    kept = valid_frozen_parameters(nested_frozen, nested_data)
    if kept == %{}, do: :drop, else: kept
  end

  defp valid_frozen_value(_value, _nested), do: :drop

  defp merge_params!(params, init_params, path) do
    Enum.reduce(init_params, {params, []}, fn {key, value}, {params, unexpected} ->
      case params do
        %{^key => %{} = nested} when not is_struct(nested) ->
          {merged, nested_unexpected} = merge_params!(nested, value, [key | path])
          {%{params | key => merged}, nested_unexpected ++ unexpected}

        %{^key => template} ->
          {%{params | key => merge_type([key | path], template, value)}, unexpected}

        _ ->
          {params, [[key | path] | unexpected]}
      end
    end)
  end

  # A tied parameter stays a reference, its source provides the type.
  defp merge_type(_path, _template, %Axon.ModelState.SharedParameter{} = value), do: value

  defp merge_type(path, template, value) do
    expected = Nx.shape(template)
    actual = Nx.shape(value)

    if expected != actual do
      Logger.warning(
        "initial shape for parameter #{Enum.join(Enum.reverse(path), ".")} does not match the model, " <>
          "expected #{inspect(expected)}, got #{inspect(actual)}"
      )
    end

    if Nx.type(template) != Nx.type(value) do
      Logger.warning(
        "initial type for parameter #{Enum.join(Enum.reverse(path), ".")} does not match policy," <>
          " consider using Axon.MixedPrecision.cast before passing" <>
          " initial state to model initialization function to avoid" <>
          " type casts"
      )
    end

    Nx.as_type(value, Nx.type(template))
  end

  defp normalize_blocks(params, %{
         state: meta_state,
         parameters: meta_params,
         frozen_parameters: frozen,
         constraints: constraints
       }) do
    model_state = %Axon.ModelState{
      data: %{},
      state: meta_state,
      parameters: meta_params,
      frozen_parameters: frozen,
      constraints: constraints
    }

    # Blocks are kinda hacky and produce a model state,
    # so we normalize them so we get proper model metadata
    # and then have just one root-level model state struct
    Enum.reduce(params, model_state, fn
      {key, %Axon.ModelState{} = model_state}, acc_model_state ->
        acc_model_state
        |> update_in([Access.key!(:parameters)], fn state ->
          if model_state.parameters == %{},
            do: state,
            else: Map.put(state, key, model_state.parameters)
        end)
        |> update_in([Access.key!(:state)], fn state ->
          if model_state.state == %{},
            do: state,
            else: Map.put(state, key, model_state.state)
        end)
        |> update_in([Access.key!(:frozen_parameters)], fn frozen ->
          if model_state.frozen_parameters == %{},
            do: frozen,
            else: Map.put(frozen, key, model_state.frozen_parameters)
        end)
        |> update_in([Access.key!(:constraints)], fn constraints ->
          if model_state.constraints == %{},
            do: constraints,
            else: Map.put(constraints, key, model_state.constraints)
        end)
        |> update_in([Access.key!(:data)], fn state ->
          Map.put(state, key, model_state.data)
        end)

      {key, data}, acc_model_state ->
        update_in(acc_model_state, [Access.key!(:data)], &Map.put(&1, key, data))
    end)
  end

  def compile(graph, _opts) do
    raise ArgumentError,
          "attempting to compile model functions from" <>
            " an unrecognized graph #{inspect(graph)}, if you" <>
            " are attempting to compile a model with a container" <>
            " output, use `Axon.container`"
  end

  defp to_model_funs(id, nodes, {cache, op_counts, block_cache, model_state_meta}, config) do
    case cache do
      %{^id => {int_id, _}} ->
        {int_id, {cache, op_counts, block_cache, model_state_meta}}

      %{} ->
        {id, model_funs, cache, op_counts, block_cache, model_state_meta} =
          recur_model_funs(
            nodes[id],
            nodes,
            {cache, op_counts, block_cache, model_state_meta},
            config
          )

        int_id = map_size(cache)

        {int_id,
         {Map.put(cache, id, {int_id, model_funs}), op_counts, block_cache, model_state_meta}}
    end
  end

  defp call_predict_cache(parent_id, params, inputs, state, cache, result_cache, fn_stacktrace) do
    key = {:predict_cache, parent_id}

    case result_cache do
      %{^key => {expr, cached_state}} ->
        # The cached state only covers the layers below this node, so keep
        # what was accumulated from its siblings in the meantime
        {expr, {Map.merge(cached_state, state), result_cache}}

      %{} ->
        {expr, {state, result_cache}} =
          cache[parent_id][:predict].(params, inputs, state, cache, result_cache, fn_stacktrace)

        {expr, {state, Map.put(result_cache, key, {expr, state})}}
    end
  end

  defp call_init_cache(parent_id, template, params, cache, result_cache, fn_stacktrace, keys) do
    key = {:init_cache, parent_id}

    {parent_template, {parent_params, result_cache}} =
      case result_cache do
        %{^key => {parent_template, parent_params}} ->
          {parent_template, {parent_params, result_cache}}

        %{} ->
          {parent_template, {parent_params, result_cache}} =
            cache[parent_id][:init].(template, cache, result_cache, fn_stacktrace, keys)

          {parent_template,
           {parent_params, Map.put(result_cache, key, {parent_template, parent_params})}}
      end

    {parent_template, {Map.merge(parent_params, params), result_cache}}
  end

  # If the node is ignored for the current mode, we pass through and recur next
  defp recur_model_funs(
         %Axon.Node{id: id, mode: node_mode, parent: [parent | _]},
         nodes,
         {cache, op_counts, block_cache, model_state_meta},
         config
       )
       when node_mode != :both and node_mode != config.mode do
    {parent_id, {cache, op_counts, block_cache, model_state_meta}} =
      to_model_funs(parent, nodes, {cache, op_counts, block_cache, model_state_meta}, config)

    predict_fun = fn params, inputs, state, cache, result_cache, fn_stacktrace ->
      call_predict_cache(parent_id, params, inputs, state, cache, result_cache, fn_stacktrace)
    end

    init_fun = fn template, cache, result_cache, fn_stacktrace, keys ->
      call_init_cache(parent_id, template, %{}, cache, result_cache, fn_stacktrace, keys)
    end

    model_funs = %{predict: predict_fun, init: init_fun}
    {id, model_funs, cache, op_counts, block_cache, model_state_meta}
  end

  defp recur_model_funs(
         %Axon.Node{id: id, name: name_fn, op: :constant, opts: [value: tensor], policy: policy},
         _nodes,
         {cache, op_counts, block_cache, model_state_meta},
         %{print_values: print_values}
       ) do
    name = name_fn.(:constant, op_counts)
    op_counts = Map.update(op_counts, :constant, 1, fn x -> x + 1 end)
    tensor = Nx.backend_copy(tensor, Nx.BinaryBackend)

    predict_fun = fn _params, _inputs, state, _cache, result_cache, _fn_stacktrace ->
      out =
        tensor
        |> safe_policy_cast(policy, :output)
        |> maybe_print_values(name, print_values)

      {out, {state, result_cache}}
    end

    init_fun = fn _template, _cache, result_cache, _fn_stacktrace, _keys ->
      {Nx.shape(tensor), {%{}, result_cache}}
    end

    model_funs = %{predict: predict_fun, init: init_fun}
    {id, model_funs, cache, op_counts, block_cache, model_state_meta}
  end

  defp recur_model_funs(
         %Axon.Node{
           id: id,
           op: :input,
           hooks: hooks,
           name: name_fn,
           opts: input_opts
         },
         nodes,
         {cache, op_counts, block_cache, model_state_meta},
         %{mode: mode, print_values: print_values, validate_inputs?: validate_inputs?}
       ) do
    optional? = Keyword.fetch!(input_opts, :optional)
    input_shape = Keyword.fetch!(input_opts, :shape)
    # Use Keyword.get so models built before :names existed still compile
    names = Keyword.get(input_opts, :names)
    name = name_fn.(:input, op_counts)
    op_counts = Map.update(op_counts, :input, 1, fn x -> x + 1 end)
    all_inputs = get_all_inputs(nodes)

    predict_fun = fn _params, inputs, state, _cache, result_cache, _fn_stacktrace ->
      value = get_input(all_inputs, inputs, name, optional?)

      if validate_inputs?, do: validate_input_shape!(name, value, input_shape)

      value = rename_input(value, name, names)

      res =
        value
        |> apply_hooks(name, :forward, mode, hooks)
        |> apply_hooks(name, :backward, mode, hooks)
        |> maybe_print_values(name, print_values)

      {res, {state, result_cache}}
    end

    init_fun = fn template, _cache, result_cache, _fn_stacktrace, _keys ->
      input = get_input(all_inputs, template, name, optional?)

      if validate_inputs?, do: validate_input_shape!(name, input, input_shape)

      input = rename_input(input, name, names)

      {Nx.to_template(input), {%{}, result_cache}}
    end

    model_funs = %{predict: predict_fun, init: init_fun}
    {id, model_funs, cache, op_counts, block_cache, model_state_meta}
  end

  defp recur_model_funs(
         %Axon.Node{id: id, op: :optional, parent: [parent]},
         nodes,
         {cache, op_counts, block_cache, model_state_meta},
         config
       ) do
    {parent_id, {cache, op_counts, block_cache, model_state_meta}} =
      to_model_funs(parent, nodes, {cache, op_counts, block_cache, model_state_meta}, config)

    predict_fun = fn params, inputs, state, cache, result_cache, fn_stacktrace ->
      {out, {state, result_cache}} =
        call_predict_cache(parent_id, params, inputs, state, cache, result_cache, fn_stacktrace)

      out = with %Axon.None{} <- out, do: %Axon.None{__propagate__: false}

      {out, {state, result_cache}}
    end

    init_fun = fn template, cache, result_cache, fn_stacktrace, keys ->
      {out, {params, result_cache}} =
        call_init_cache(parent_id, template, %{}, cache, result_cache, fn_stacktrace, keys)

      out = with %Axon.None{} <- out, do: %Axon.None{__propagate__: false}

      {out, {params, result_cache}}
    end

    model_funs = %{predict: predict_fun, init: init_fun}
    {id, model_funs, cache, op_counts, block_cache, model_state_meta}
  end

  defp recur_model_funs(
         %Axon.Node{
           id: id,
           op: :block,
           parent: parents,
           opts: [block_fun: block_fun, block_id: block_id],
           name: name_fn
         },
         nodes,
         cache_and_counts,
         config
       ) do
    {parent_ids, {cache, op_counts, block_cache, model_state_meta}} =
      Enum.map_reduce(
        parents,
        cache_and_counts,
        &to_model_funs(&1, nodes, &2, config)
      )

    {{block_init_fun, block_predict_fun}, block_name, block_cache, op_counts} =
      case block_cache do
        %{^block_id => {funs, name}} = block_cache ->
          {funs, name, block_cache, op_counts}

        %{} ->
          inputs = Enum.with_index(parents, fn _, i -> Axon.input("subgraph#{i}") end)
          funs = build(apply(block_fun, inputs), debug?: config.debug?)
          name = name_fn.(:block, op_counts)
          op_counts = Map.update(op_counts, :block, 1, fn x -> x + 1 end)
          {funs, name, Map.put(block_cache, block_id, {funs, name}), op_counts}
      end

    predict_fun = fn params, inputs, state, cache, result_cache, fn_stacktrace ->
      # Recurse graph inputs and invoke cache to get parent results,
      # state, and result_cache and then apply dtype policy and hooks
      # to each input
      {layer_inputs, {state, result_cache, none?}} =
        Enum.map_reduce(
          parent_ids,
          {state, result_cache, false},
          fn parent_id, {state, result_cache, none?} ->
            {layer_input, {state, result_cache}} =
              call_predict_cache(
                parent_id,
                params,
                inputs,
                state,
                cache,
                result_cache,
                fn_stacktrace
              )

            none? = none? or propagating_none?(layer_input)

            {layer_input, {state, result_cache, none?}}
          end
        )

      if none? do
        {%Axon.None{}, {state, result_cache}}
      else
        block_params = params[block_name] || %{}

        inputs =
          layer_inputs
          |> Enum.with_index()
          |> Map.new(fn {input, i} -> {"subgraph#{i}", input} end)

        result = apply(block_predict_fun, [Axon.ModelState.new(block_params), inputs])

        {out_result, out_state} =
          case result do
            # Make sure the none is non-propagating
            %Axon.None{} -> %Axon.None{}
            %{prediction: pred_expr, state: state_expr} -> {pred_expr, state_expr}
            result -> {result, %{}}
          end

        state =
          if map_size(out_state) == 0 do
            state
          else
            Map.put(state, block_name, out_state)
          end

        out_result = maybe_print_values(out_result, block_name, config.print_values)

        {out_result, {state, result_cache}}
      end
    end

    init_fun = fn template, cache, result_cache, fn_stacktrace, keys ->
      {parent_templates, {parent_params, result_cache, none?}} =
        Enum.map_reduce(parent_ids, {%{}, result_cache, false}, fn
          parent_id, {params, result_cache, none?} ->
            {parent_template, {params, result_cache}} =
              call_init_cache(
                parent_id,
                template,
                params,
                cache,
                result_cache,
                fn_stacktrace,
                keys
              )

            none? = none? or propagating_none?(parent_template)
            {parent_template, {params, result_cache, none?}}
        end)

      if none? do
        {%Axon.None{}, {parent_params, result_cache}}
      else
        templates =
          parent_templates
          |> Enum.with_index()
          |> Map.new(fn {template, i} -> {"subgraph#{i}", Nx.broadcast(0.0, template)} end)

        block_params = apply(block_init_fun, [templates, Axon.ModelState.empty()])

        params =
          if block_params == %{} do
            %{}
          else
            Map.put(parent_params, block_name, block_params)
          end

        {pred_expr, {_, result_cache}} =
          predict_fun.(params, template, %{}, cache, result_cache, fn_stacktrace)

        {Nx.to_template(pred_expr), {params, result_cache}}
      end
    end

    model_funs = %{predict: predict_fun, init: init_fun}
    {id, model_funs, cache, op_counts, block_cache, model_state_meta}
  end

  defp recur_model_funs(
         %Axon.Node{
           id: id,
           op: :deferred,
           parent: parents,
           opts: [factory: factory, num_parents: _num_parents],
           name: name_fn
         },
         nodes,
         cache_and_counts,
         config
       ) do
    {parent_ids, {cache, op_counts, block_cache, model_state_meta}} =
      Enum.map_reduce(
        parents,
        cache_and_counts,
        &to_model_funs(&1, nodes, &2, config)
      )

    name = name_fn.(:deferred, op_counts)
    op_counts = Map.update(op_counts, :deferred, 1, fn x -> x + 1 end)

    # The subgraph can only be constructed once the parent templates are
    # known, which is inside the init/predict closures rather than during
    # graph traversal. Rather than memoizing the result across those
    # closures, we rebuild it from the templates in both. The factory is a
    # pure function of its templates, so both paths agree, and because
    # `Axon.build/2` wraps init and predict in `Nx.Defn.jit/2` this runs
    # once per trace rather than once per call.
    materialize_funs = fn parent_templates ->
      placeholders =
        Enum.map(0..(length(parent_templates) - 1), fn i ->
          Axon.input("subgraph#{i}")
        end)

      factory_args =
        placeholders
        |> Enum.zip(parent_templates)
        |> Enum.map(fn {p, t} -> {p, t} end)

      subgraph = apply(factory, factory_args)

      unless match?(%Axon{}, subgraph) do
        raise ArgumentError,
              "Axon.deferred factory must return an %Axon{} struct, got: " <>
                inspect(subgraph)
      end

      build(subgraph, debug?: config.debug?, mode: config.mode)
    end

    predict_fun = fn params, inputs, state, cache, result_cache, fn_stacktrace ->
      {layer_inputs, {state, result_cache, none?}} =
        Enum.map_reduce(
          parent_ids,
          {state, result_cache, false},
          fn parent_id, {state, result_cache, none?} ->
            {layer_input, {state, result_cache}} =
              call_predict_cache(
                parent_id,
                params,
                inputs,
                state,
                cache,
                result_cache,
                fn_stacktrace
              )

            none? = none? or propagating_none?(layer_input)
            {layer_input, {state, result_cache, none?}}
          end
        )

      if none? do
        {%Axon.None{}, {state, result_cache}}
      else
        parent_templates = Enum.map(layer_inputs, &Nx.to_template/1)
        {_sub_init_fn, sub_predict_fn} = materialize_funs.(parent_templates)

        sub_params = params[name] || %{}

        sub_inputs =
          layer_inputs
          |> Enum.with_index()
          |> Map.new(fn {input, i} -> {"subgraph#{i}", input} end)

        result = apply(sub_predict_fn, [Axon.ModelState.new(sub_params), sub_inputs])

        {out_result, out_state} =
          case result do
            %Axon.None{} -> {%Axon.None{}, %{}}
            %{prediction: pred_expr, state: state_expr} -> {pred_expr, state_expr}
            result -> {result, %{}}
          end

        state =
          if map_size(out_state) == 0 do
            state
          else
            Map.put(state, name, out_state)
          end

        {out_result, {state, result_cache}}
      end
    end

    init_fun = fn template, cache, result_cache, fn_stacktrace, keys ->
      {parent_templates, {parent_params, result_cache, none?}} =
        Enum.map_reduce(parent_ids, {%{}, result_cache, false}, fn
          parent_id, {params, result_cache, none?} ->
            {parent_template, {params, result_cache}} =
              call_init_cache(
                parent_id,
                template,
                params,
                cache,
                result_cache,
                fn_stacktrace,
                keys
              )

            none? = none? or propagating_none?(parent_template)
            {parent_template, {params, result_cache, none?}}
        end)

      if none? do
        {%Axon.None{}, {parent_params, result_cache}}
      else
        {sub_init_fn, _sub_predict_fn} = materialize_funs.(parent_templates)

        sub_input_templates =
          parent_templates
          |> Enum.with_index()
          |> Map.new(fn {t, i} -> {"subgraph#{i}", Nx.broadcast(0.0, t)} end)

        sub_model_state = sub_init_fn.(sub_input_templates, Axon.ModelState.empty())

        params =
          if sub_model_state.data == %{} do
            parent_params
          else
            Map.put(parent_params, name, sub_model_state)
          end

        {pred_expr, {_, result_cache}} =
          predict_fun.(params, template, %{}, cache, result_cache, fn_stacktrace)

        {Nx.to_template(pred_expr), {params, result_cache}}
      end
    end

    model_funs = %{predict: predict_fun, init: init_fun}
    {id, model_funs, cache, op_counts, block_cache, model_state_meta}
  end

  defp recur_model_funs(
         %Axon.Node{
           id: id,
           name: name_fn,
           op: op,
           parent: inputs,
           parameters: layer_params,
           args: args,
           opts: opts,
           global_options: global_options,
           policy: policy,
           hooks: hooks,
           op_name: op_name,
           stacktrace: stacktrace
         },
         nodes,
         cache_and_counts,
         %{
           mode: mode,
           debug?: debug?,
           global_layer_options: global_layer_options,
           print_values: print_values
         } = config
       )
       when (is_function(op) or is_atom(op)) and is_list(inputs) do
    # Traverse to accumulate cache and get parent_ids for
    # application within the function. We work only with
    # functions and IDs to avoid leaking entire graphs into
    # the closure
    {parent_ids, {cache, op_counts, block_cache, model_state_meta}} =
      Enum.map_reduce(
        inputs,
        cache_and_counts,
        &to_model_funs(&1, nodes, &2, config)
      )

    # Names are computed lazily, so compute name from current
    # op and aggregate op_counts.
    name = name_fn.(op_name, op_counts)
    op_counts = Map.update(op_counts, op_name, 1, fn x -> x + 1 end)

    # Use the layer's resolved name for its random keys. Enumerating the nodes
    # map separately can assign a different name to the same layer.
    model_state_meta =
      Map.update!(model_state_meta, :key_data, &get_node_keys(id, name, layer_params, &1))

    # Get parameter metadata for the layer
    model_state_meta =
      Enum.reduce(layer_params, model_state_meta, fn
        %{kind: :parameter, frozen: frozen?, name: param_name, constraint: constraint}, acc ->
          meta =
            Map.update!(acc, :parameters, fn layer_meta ->
              Map.update(layer_meta, name, [param_name], &[param_name | &1])
            end)

          meta =
            if frozen? do
              Map.update!(meta, :frozen_parameters, fn layer_meta ->
                Map.update(layer_meta, name, [param_name], &[param_name | &1])
              end)
            else
              meta
            end

          if constraint do
            Map.update!(meta, :constraints, fn layer_meta ->
              Map.update(
                layer_meta,
                name,
                %{param_name => constraint},
                &Map.put(&1, param_name, constraint)
              )
            end)
          else
            meta
          end

        %{kind: :state, name: param_name}, acc ->
          Map.update!(acc, :state, fn layer_meta ->
            Map.update(layer_meta, name, [param_name], &[param_name | &1])
          end)
      end)

    stacktrace = if debug?, do: stacktrace, else: []

    # Each model builds two functions: predict_fun and init_fun
    predict_fun =
      &layer_predict_fun(
        &1,
        &2,
        &3,
        &4,
        &5,
        &6,
        op,
        op_name,
        parent_ids,
        name,
        args,
        opts,
        global_options,
        policy,
        layer_params,
        hooks,
        mode,
        global_layer_options,
        print_values,
        stacktrace
      )

    init_fun =
      &layer_init_fun(
        id,
        &1,
        &2,
        &3,
        &4,
        &5,
        parent_ids,
        name,
        predict_fun,
        layer_params,
        policy,
        hooks
      )

    model_funs = %{predict: predict_fun, init: init_fun}
    {id, model_funs, cache, op_counts, block_cache, model_state_meta}
  end

  # Checks the value given for an input against the shape declared in
  # `Axon.input/2`. Undeclared shapes and omitted optional inputs pass.
  defp validate_input_shape!(_name, _value, nil), do: :ok
  defp validate_input_shape!(_name, %Axon.None{}, _shape), do: :ok

  defp validate_input_shape!(name, value, shape),
    do: check_input_shape!(name, value, shape, [])

  defp check_input_shape!(name, value, shape, path) do
    cond do
      shape_tuple?(shape) -> check_input_leaf!(name, value, shape, path)
      is_tuple(shape) -> check_input_tuple!(name, value, shape, path)
      is_map(shape) -> check_input_map!(name, value, shape, path)
    end
  end

  # Same rule as Axon.Shape.input/1: an empty tuple or a tuple starting
  # with a dimension is a shape, any other tuple is a container.
  defp shape_tuple?(shape) when is_tuple(shape) do
    tuple_size(shape) == 0 or is_integer(elem(shape, 0)) or is_nil(elem(shape, 0))
  end

  defp shape_tuple?(_), do: false

  defp check_input_leaf!(name, value, shape, path) do
    value_shape =
      case value do
        %Nx.Tensor{} -> Nx.shape(value)
        number when is_number(number) -> {}
        _ -> raise_input_mismatch!(name, shape, value, path)
      end

    cond do
      tuple_size(value_shape) != tuple_size(shape) ->
        raise ArgumentError,
              "invalid input #{input_label(name, path)}: expected rank #{tuple_size(shape)}" <>
                " (#{inspect(shape)}), got rank #{tuple_size(value_shape)}" <>
                " (#{inspect(value_shape)})"

      Axon.Shape.compatible?(value_shape, shape) ->
        :ok

      true ->
        {actual, expected, index} =
          [Tuple.to_list(value_shape), Tuple.to_list(shape)]
          |> Enum.zip()
          |> Enum.with_index()
          |> Enum.find_value(fn {{d1, d2}, index} ->
            if d1 != d2 and d2 != nil, do: {d1, d2, index}
          end)

        raise ArgumentError,
              "invalid input #{input_label(name, path)}: expected shape #{inspect(shape)}" <>
                " (nil means any size), got #{inspect(value_shape)}." <>
                " Dimension #{index} is #{actual}, expected #{expected}."
    end
  end

  defp check_input_tuple!(name, value, shape, path)
       when is_tuple(value) and tuple_size(value) == tuple_size(shape) do
    Enum.zip_reduce(Tuple.to_list(shape), Tuple.to_list(value), 0, fn shape_elem,
                                                                      value_elem,
                                                                      index ->
      check_input_shape!(name, value_elem, shape_elem, path ++ [index])
      index + 1
    end)

    :ok
  end

  defp check_input_tuple!(name, value, shape, path),
    do: raise_input_mismatch!(name, shape, value, path)

  defp check_input_map!(name, %{} = value, shape, path) when not is_struct(value) do
    if Map.keys(value) -- Map.keys(shape) != [] or map_size(value) != map_size(shape) do
      raise_input_mismatch!(name, shape, value, path)
    end

    Enum.each(shape, fn {key, shape_elem} ->
      check_input_shape!(name, Map.fetch!(value, key), shape_elem, path ++ [key])
    end)
  end

  defp check_input_map!(name, value, shape, path),
    do: raise_input_mismatch!(name, shape, value, path)

  defp raise_input_mismatch!(name, shape, value, path) do
    raise ArgumentError,
          "invalid input #{input_label(name, path)}: expected #{inspect(shape)}" <>
            " (nil means any size), got #{inspect(input_value_shapes(value))}"
  end

  defp input_label(name, []), do: inspect(name)
  defp input_label(name, path), do: "#{inspect(name)} at #{inspect(path)}"

  defp input_value_shapes(%Nx.Tensor{} = tensor), do: Nx.shape(tensor)
  defp input_value_shapes(number) when is_number(number), do: {}
  defp input_value_shapes(%_{} = struct), do: struct

  defp input_value_shapes(tuple) when is_tuple(tuple),
    do: tuple |> Tuple.to_list() |> Enum.map(&input_value_shapes/1) |> List.to_tuple()

  defp input_value_shapes(%{} = map),
    do: Map.new(map, fn {k, v} -> {k, input_value_shapes(v)} end)

  defp input_value_shapes(other), do: other

  defp get_all_inputs(nodes) do
    nodes
    |> Enum.filter(fn {_, %{op: op}} -> op == :input end)
    |> Enum.map(fn {_, %{name: name_fn}} ->
      # inputs require a name, so we can just ignore op counts
      name_fn.(:input, %{})
    end)
    |> Enum.uniq()
  end

  defp rename_input(value, _name, nil), do: value
  defp rename_input(%Axon.None{} = none, _name, _names), do: none

  defp rename_input(%Nx.Tensor{} = tensor, name, names) do
    actual = Nx.names(tensor)

    merged =
      if length(actual) == length(names) do
        # declared names win over nil, incoming names are kept where
        # the input declares nil, and conflicting names are an error
        Enum.zip_with(actual, names, fn
          actual_name, nil ->
            actual_name

          nil, declared_name ->
            declared_name

          same, same ->
            same

          _, _ ->
            raise ArgumentError,
                  "input #{inspect(name)} expected axis names #{inspect(names)}," <>
                    " but received a tensor with names #{inspect(actual)}"
        end)
      else
        # let Nx raise its rank mismatch error
        names
      end

    Nx.rename(tensor, Axon.Shape.validate_axis_names!(merged))
  end

  defp rename_input(other, name, _names) do
    raise ArgumentError,
          "input #{inspect(name)} declares axis names, so it must receive" <>
            " a tensor, got: #{inspect(other)}"
  end

  defp get_input(all_input_names, inputs, name, optional?) do
    res =
      case {all_input_names, inputs} do
        {[^name], %Nx.Tensor{} = inputs} ->
          inputs

        {_, %Nx.Tensor{}} ->
          raise ArgumentError,
                "ambiguous input given to the model," <>
                  " expected inputs with names #{inspect(all_input_names)}" <>
                  " but received a single tensor as input"

        {_, %{} = inputs} ->
          inputs[name]

        {[^name], inputs} when is_tuple(inputs) ->
          inputs

        _ ->
          raise ArgumentError,
                "invalid input given to model," <>
                  " expected input to be a tensor or a map" <>
                  " corresponding to correct input names"
      end

    case {res, optional?} do
      {nil, false} ->
        raise ArgumentError,
              "unable to find input #{name} for model given to predict," <>
                " you must provide an input tensor for every required" <>
                " input specified in the graph"

      {nil, true} ->
        %Axon.None{}

      {value, _optional?} ->
        value
    end
  end

  # Sub-inference functions contain `params` - trainable parameters
  # passed to `predict`, `inputs` - inputs passed to `predict`, `state` -
  # an accumulator of layer state during the recursive building of the
  # inference function, `cache` - the built function cache for accessing
  # previous layer expressions, and `result_cache` - cached results to
  # avoid recomputing expressions in combined graphs.
  defp layer_predict_fun(
         params,
         inputs,
         init_state,
         cache,
         result_cache,
         fn_stacktrace,
         op,
         op_name,
         parent_ids,
         name,
         args,
         opts,
         global_options,
         policy,
         layer_params,
         hooks,
         mode,
         global_layer_options,
         print_values,
         layer_stacktrace
       ) do
    # Recurse graph inputs and invoke cache to get parent results,
    # state, and result_cache and then apply dtype policy and hooks
    # to each input
    {layer_inputs, {parent_state, result_cache, none?}} =
      Enum.map_reduce(
        parent_ids,
        {%{}, result_cache, false},
        fn parent_id, {state, result_cache, none?} ->
          {layer_input, {state, result_cache}} =
            call_predict_cache(
              parent_id,
              params,
              inputs,
              state,
              cache,
              result_cache,
              fn_stacktrace
            )

          none? = none? or propagating_none?(layer_input)

          layer_input =
            layer_input
            |> safe_policy_cast(policy, :compute)
            |> apply_hooks(name, :pre_forward, mode, hooks)

          {layer_input, {state, result_cache, none?}}
        end
      )

    # there's an issue where stateful layers can have the same input,
    # which means that if they're in the same container the "parent" state
    # will get wiped out. This happens with RNNs, so we fix that here
    state = Map.merge(init_state, parent_state)

    if none? do
      {%Axon.None{}, {state, result_cache}}
    else
      # Parameters are just accessed in the layer sub-map of the nested
      # parameter map, so we just need to extract them and then apply
      # freezing and dtype policy. Parameters may be SharedParameter
      # structs for tied weights, which are resolved to their source.
      parameter_inputs =
        Enum.map(layer_params, fn %{name: v, frozen: frz} ->
          resolve_parameter!(params, name, v, frz, policy)
        end)

      # Reorder the inputs according to the original input ordering
      # so the function is invoked correctly
      {[], [], tensor_inputs} =
        Enum.reduce(args, {layer_inputs, parameter_inputs, []}, fn
          :layer, {[layer | rest], parameters, inputs} ->
            {rest, parameters, [layer | inputs]}

          :parameter, {layer_inputs, [param | rest], inputs} ->
            {layer_inputs, rest, [param | inputs]}
        end)

      # Compute arguments to be forwarded and ensure `:mode` is included
      # for inference/training behavior dependent functions
      layer_opts =
        opts
        |> Keyword.merge(Keyword.take(global_layer_options, global_options))
        |> Keyword.put(:mode, mode)

      args = Enum.reverse(tensor_inputs, [layer_opts])

      # For built-in layers we always just apply the equivalent function
      # in Axon.Layers. The implication of this is that every function which
      # can be invoked as a layer must have a definition in Axon.Layers even
      # if there is a distinction (e.g. with activations)
      result = apply_layer(name, op, args, layer_stacktrace, fn_stacktrace, op_name)

      result =
        case result do
          # Make sure the none is non-propagating
          %Axon.None{} -> %Axon.None{}
          result -> result
        end

      # Final stage is to extract correct output form by determining if
      # the layer had stateful output, apply hooks, and cast back to policy
      # dtype for outputs
      {out, state} =
        case result do
          %StatefulOutput{output: out, state: out_state} ->
            new_out =
              out
              |> apply_hooks(name, :forward, mode, hooks)
              |> apply_hooks(name, :backward, mode, hooks)
              |> safe_policy_cast(policy, :output)

            new_state = Map.put(state, name, out_state)
            {new_out, new_state}

          out ->
            new_out =
              out
              |> apply_hooks(name, :forward, mode, hooks)
              |> apply_hooks(name, :backward, mode, hooks)
              |> safe_policy_cast(policy, :output)

            {new_out, state}
        end

      out = maybe_print_values(out, name, print_values)

      {out, {state, result_cache}}
    end
  end

  defp apply_layer(name, op, args, layer_stacktrace, fn_stacktrace, op_name) do
    try do
      result =
        case op do
          op when is_function(op) ->
            apply(op, args)

          op when is_atom(op) ->
            apply(Axon.Layers, op, args)
        end

      case result do
        out when is_tuple(out) ->
          out

        %Axon.None{} = out ->
          out

        %Axon.StatefulOutput{output: %Nx.Tensor{} = out} = stateful ->
          out = Nx.Defn.Expr.metadata(Nx.Defn.Expr.tensor(out), %{axon_layer: op_name})
          %{stateful | output: out}

        %Nx.Tensor{data: %{op: :metadata, args: [arg, metadata]} = expr} = out ->
          %{out | data: %{expr | args: [arg, Map.put(metadata, :axon_layer, op_name)]}}

        %Nx.Tensor{} = out ->
          Nx.Defn.Expr.metadata(Nx.Defn.Expr.tensor(out), %{axon_layer: op_name})

        out ->
          out
      end
    rescue
      exception ->
        # outside_apply is the internal compiler stacktrace.
        # Print it when debugging compiler bugs.
        {inside_apply, _outside_apply} =
          Enum.split_while(__STACKTRACE__, fn {mod, fun, _arity, _info} ->
            mod != __MODULE__ and fun != :apply_layer
          end)

        mfa =
          case op do
            op when is_function(op) ->
              {:module, module} = Function.info(op, :module)
              {:name, name} = Function.info(op, :name)
              {module, name, length(args)}

            op when is_atom(op) ->
              {Axon.Layers, op, length(args)}
          end

        reraise Axon.CompileError,
                [
                  exception: exception,
                  name: name,
                  mfa: mfa,
                  layer_stacktrace: layer_stacktrace,
                  compile_stacktrace: inside_apply
                ],
                fn_stacktrace
    end
  end

  defp layer_init_fun(
         layer_id,
         template,
         cache,
         result_cache,
         fn_stacktrace,
         keys,
         parent_ids,
         name,
         predict_fun,
         parameters,
         %{params: dtype},
         hooks
       ) do
    {parent_templates, {parent_params, result_cache, none?}} =
      Enum.map_reduce(parent_ids, {%{}, result_cache, false}, fn
        parent_id, {params, result_cache, none?} ->
          {parent_template, {params, result_cache}} =
            call_init_cache(parent_id, template, params, cache, result_cache, fn_stacktrace, keys)

          none? = none? or propagating_none?(parent_template)
          {parent_template, {params, result_cache, none?}}
      end)

    if none? do
      {%Axon.None{}, {parent_params, result_cache}}
    else
      layer_params =
        Enum.reduce(parameters, %{}, fn param, layer_params ->
          init_param(layer_id, param, layer_params, parent_templates, dtype, keys)
        end)

      layer_params = apply_hooks(layer_params, name, :initialize, nil, hooks)

      params =
        if layer_params == %{} do
          parent_params
        else
          Map.put(parent_params, name, layer_params)
        end

      {pred_expr, {_, result_cache}} =
        predict_fun.(params, template, %{}, cache, result_cache, fn_stacktrace)

      {Nx.to_template(pred_expr), {params, result_cache}}
    end
  end

  defp init_param(layer_id, param, layer_params, parent_templates, dtype, keys) do
    %{name: name, template: template, initializer: initializer} = param

    template =
      case template do
        template_fun when is_function(template) ->
          apply(template_fun, parent_templates)

        %Nx.Tensor{} = template ->
          template

        other ->
          raise "unsupported parameter template, template must be a template tensor or function, got #{inspect(other)}"
      end

    # TODO: We might just need to forward the template
    shape = Nx.shape(template)
    dtype = dtype || Nx.type(template)

    params = apply_initializer(layer_id, initializer, name, shape, dtype, keys)

    Map.put(layer_params, name, params)
  end

  defp apply_initializer(_layer_id, initializer, _name, shape, type, _keys)
       when is_function(initializer, 2) do
    initializer.(shape, type)
  end

  defp apply_initializer(layer_id, initializer, name, shape, type, keys)
       when is_function(initializer, 3) do
    initializer.(shape, type, keys[layer_id][name])
  end

  defp maybe_freeze(param, false), do: param
  defp maybe_freeze(%Nx.Tensor{} = param, true), do: Nx.Defn.Kernel.stop_grad(param)

  defp maybe_freeze(%Axon.Quantization.QTensor{} = param, true) do
    %{
      param
      | value: maybe_freeze(param.value, true),
        scale: maybe_freeze(param.scale, true),
        zero_point: maybe_freeze(param.zero_point, true)
    }
  end

  defp maybe_freeze(%{} = param, true) when not is_struct(param) do
    Map.new(param, fn {key, value} -> {key, maybe_freeze(value, true)} end)
  end

  defp maybe_freeze(param, true), do: param

  defp maybe_print_values(value, layer, true) do
    Nx.Defn.Kernel.print_value(value, label: layer)
  end

  defp maybe_print_values(value, _, _), do: value

  defp apply_hooks(res, layer_name, event, mode, hooks) do
    hooks
    |> Enum.reverse()
    |> Enum.reduce(res, fn {on_event, on_mode, hook_fn}, expr ->
      event? = on_event == event or on_event == :all
      mode? = on_mode == mode or on_mode == :both or mode == nil

      if event? and mode? do
        if on_event == :backward do
          Nx.Defn.Kernel.custom_grad(expr, [expr], fn g ->
            hooked_g = Nx.Defn.Kernel.io_call(g, String.to_atom(layer_name), hook_fn)
            [hooked_g]
          end)
        else
          Nx.Defn.Kernel.io_call(expr, String.to_atom(layer_name), hook_fn)
        end
      else
        expr
      end
    end)
  end

  defp safe_policy_cast(container_or_tensor, policy, variable_type) do
    case container_or_tensor do
      %Axon.None{} = none ->
        none

      container_or_tensor ->
        Axon.MixedPrecision.cast(policy, container_or_tensor, variable_type)
    end
  end

  defp propagating_none?(%Axon.None{__propagate__: true}), do: true
  defp propagating_none?(_), do: false

  defp resolve_parameter!(params, layer_name, param_name, freeze?, policy) do
    # Special case where this is a SharedParameter at the layer level, so we
    # need to resolve that before forwarding. Otherwise this falls through and
    # is handled at the next step
    layer_params =
      with %Axon.ModelState.SharedParameter{path: path} <- params[layer_name] do
        get_in(params, path)
      end

    parameter =
      case layer_params[param_name] do
        nil ->
          raise ArgumentError,
                "parameter #{inspect(param_name)} for layer: #{inspect(layer_name)}" <>
                  " was not present in the given parameter map, this can" <>
                  " happen if you are using parameters intended for another" <>
                  " model or did not initialize portions of your model with" <>
                  " Axon.init/3"

        %Axon.ModelState.SharedParameter{path: path, transform: transform} ->
          tensor =
            with nil <- get_in(params, path) do
              raise ArgumentError,
                    "shared parameter for #{inspect(param_name)} in layer:" <>
                      " #{inspect(layer_name)}, references non-existent parameter" <>
                      " #{inspect(path)}"
            end

          if transform, do: transform.(tensor), else: tensor

        parameter ->
          parameter
      end

    safe_policy_cast(maybe_freeze(parameter, freeze?), policy, :compute)
  end

  defp us_to_ms(time), do: Float.round(time / 1000, 1)
end

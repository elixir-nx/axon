defmodule Axon.Loop do
  @moduledoc """
  Abstraction for modeling a reduction of a dataset with an accumulated
  state for a number of epochs.

  Inspired heavily by [PyTorch Ignite](https://pytorch.org/ignite/index.html).

  The main abstraction is the `%Axon.Loop{}` struct, which controls a nested
  reduction of the form:

      Enum.reduce(1..max_epochs, state, fn epoch, state ->
        Enum.reduce(data, state, &batch_step/2)
      end)

  `data` is assumed to be an `Enumerable` or `Stream` of input data which is
  handled by a processing function, `batch_step`. The purpose of the loop
  abstraction is to take away much of the boilerplate code used in solving machine
  learning tasks. Tasks such as normalizing a dataset, hyperparameter optimization,
  or training machine learning models boil down to writing one function:

      defn batch_step(batch, state) do
        # ...do something with batch...
        updated_state
      end

  For tasks such as training a neural network, `state` will encapsulate things
  such as model and optimizer state. For supervised learning tasks, `batch_step`
  might look something like:

      defn batch_step({inputs, targets}, state) do
        %{parameters: params, optimizer_state: optim_state} = state

        gradients = grad(params, objective_fn.(&1, inputs, targets))
        {updates, new_optim_state} = optimizer.(optim_state, params, gradients)

        new_params = apply_updates(params, updates)

        %{parameters: new_params, optimizer_state: optim_state}
      end

  `batch_step` takes a batch of `{input, target}` pairs and the current state,
  and updates the model parameters based on the gradients received from some arbitrary
  objective function. This function will run in a nested loop, iterating over the entire
  dataset for `N` epochs before finally returning the trained model state. By defining
  1 function, we've created a training loop that works for most machine learning models.

  In actuality, the loop abstraction accumulates a struct, `%Axon.Loop.State{}`, which looks
  like (assuming `container` is a generic Elixir container of tensors, e.g. map, tuple, etc.):

      %Axon.Loop.State{
        epoch: integer(),
        max_epoch: non_neg_integer() | :infinity,
        iteration: integer(),
        max_iteration: integer(),
        metrics: map(string(), container()),
        times: map(integer(), integer()),
        step_state: container()
      }

  `batch_step` takes in the batch and the step state field and returns a `step_state`,
  which is a generic container of state accumulated at each iteration. The rest of the fields
  in the state struct are updated automatically behind the scenes.

  The loop must start from some initial step state, thus most tasks must also provide
  an additional initialization function to provide some starting point for the step
  state. For machine learning tasks, the initialization function will return things like
  initial model parameters and optimizer state.

  The final output of the loop is the accumulated final state. If you are only interested
  in specific values, you can extract them from the returned state. For example, loops
  built with `Axon.Loop.trainer/4` keep the trained model state in the step state:

      %Axon.Loop.State{step_state: %{model_state: model_state}} =
        Axon.Loop.run(loop, data)

  ## Initialize and Step

  The core of the Axon loop are the init and step functions. The initialization is an
  arity-0 function which provides an initial step state:

      init = fn ->
        %{params: Axon.init(model)}
      end

  While the step function is the `batch_step` function mentioned earlier:

      step = fn data, state ->
        new_state = # ...do something...
        new_state
      end

  Note that any optimization and training anonymous functions that need to be used in the
  `batch_step` function can be passed as extra arguments. For example:

      step_with_training_arguments = fn data, state, optimizer_update_fn, state_update_fn ->
        # ...do something...
      end

      step = &(step_with_training_arguments.(&1, &2, actual_optimizer_update_fn, actual_state_update_fn))

  ## Metrics

  Often times you want to compute metrics associated with your training iterations.
  To accomplish this, you can attach metrics to each `Axon.Loop`. Assuming a `batch_step`
  function which looks like:

      defn batch_step({inputs, targets}, state) do
        %{parameters: params, optimizer_state: optim_state} = state

        gradients = grad(params, objective_fn.(&1, inputs, targets))
        {updates, new_optim_state} = optimizer.(optim_state, params, gradients)

        new_params = apply_updates(params, updates)

        # Shown for simplicity, you can optimize this by calculating preds
        # along with the gradient calculation
        preds = model_fn.(params, inputs)

        %{
          y_true: targets,
          y_pred: preds,
          parameters: new_params,
          optimizer_state: optim_state
        }
      end

  You can attach metrics to this by using `Axon.Loop.metric/4`:

      Axon.Loop.loop(&batch_step/2)
      |> Axon.Loop.metric("Accuracy", :accuracy, fn %{y_true: y_, y_pred: y} -> [y_, y] end)
      |> Axon.Loop.run(data)

  Because metrics work directly on `step_state`, you typically need to provide a
  transform to indicate which values should be passed to your metric function. By default,
  Axon assumes a supervised training task with the fields `:y_true` and `:y_pred` present
  in the step state. See `Axon.Loop.metric/4` for more information.

  Metrics will be tracked in the loop state using the user-provided key. Metrics integrate
  seamlessly with the supervised metrics defined in `Axon.Metrics`. You can also use metrics
  to keep running averages of some values in the original dataset.

  ## Events and Handlers

  You can instrument several points in the loop using event handlers. By default, several events
  are fired when running a loop:

      events = [
        :started,             # After loop state initialization
        :epoch_started,       # On epoch start
        :iteration_started,   # On iteration start
        :iteration_completed, # On iteration complete
        :epoch_completed,     # On epoch complete
        :epoch_halted,        # On epoch halt, if early halted
      ]

  You can attach event handlers to events using `Axon.Loop.handle_event/4`:

      loop
      |> Axon.Loop.handle_event(:iteration_completed, &log_metrics/1, every: 100)
      |> Axon.Loop.run(data)

  The above will trigger `log_metrics/1` every 100 times the `:iteration_completed` event
  is fired. Event handlers must return a tuple `{status, state}`, where `status` is an
  atom with one of the following values:

      :continue   # Continue epoch, continue looping
      :halt_epoch # Halt the epoch, continue looping
      :halt_loop  # Halt looping

  And `state` is an updated `Axon.Loop.State` struct. Handler functions take as input
  the current loop state.

  It's important to note that event handlers are triggered in the order they are attached
  to the loop. If you have two handlers on the same event, they will trigger in order:

      loop
      |> Axon.Loop.handle_event(:epoch_completed, &normalize_state/1) # Runs first
      |> Axon.Loop.handle_event(:epoch_completed, &log_state/1) # Runs second

  You may provide filters to filter when event handlers trigger. See `Axon.Loop.handle_event/4`
  for more details on valid filters.

  ## Factories

  Axon loops are typically created from one of the factory functions provided in this
  module:

    * `Axon.Loop.loop/2` - Creates a loop from step function and an optional
      initialization function.

    * `Axon.Loop.trainer/3` - Creates a supervised training loop from model, loss, and
      optimizer.

    * `Axon.Loop.evaluator/1` - Creates a supervised evaluator loop from model.

  ## Running loops

  In order to execute a loop, you should use `Axon.Loop.run/4`, which returns the
  final `%Axon.Loop.State{}`:

      Axon.Loop.run(loop, data, %{}, epochs: 10)

  ## Resuming loops

  At times you may want to resume a loop from some previous state. You can accomplish this
  with `Axon.Loop.from_state/2`:

      loop
      |> Axon.Loop.from_state(state)
      |> Axon.Loop.run(data)
  """
  require Logger

  alias __MODULE__, as: Loop
  alias Axon.Loop.{Fused, FusedBatches, State}

  import Axon.Shared
  import Nx.Defn, only: [defnp: 2]

  @file_version 1

  @default_events [
    :started,
    :epoch_started,
    :iteration_started,
    :iteration_completed,
    :epoch_completed,
    :epoch_halted
  ]

  @default_handlers %{
    started: [],
    epoch_started: [],
    iteration_started: [],
    iteration_completed: [],
    epoch_completed: [],
    epoch_halted: [],
    halted: [],
    completed: []
  }

  @valid_axon_losses [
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

  @valid_polaris_optimizers [
    :adabelief,
    :adagrad,
    :adam,
    :adamw,
    :lamb,
    :noisy_sgd,
    :radam,
    :rmsprop,
    :sgd,
    :yogi
  ]

  @valid_axon_loss_scale [:identity, :dynamic, :static]

  @doc false
  @derive {Inspect, only: [:metrics, :handlers]}
  @enforce_keys [:init, :step]
  defstruct [
    :init,
    :step,
    :attached_state,
    :keep_gradients?,
    metrics: %{},
    handlers: @default_handlers
  ]

  ## Step Factories

  @doc """
  Creates a supervised train step from a model, loss function, and
  optimizer.

  This function is intended for more fine-grained control over the loop
  creation process. It returns a tuple of `{init_fn, step_fn}` where `init_fn`
  is an initialization function which returns an initial step state and
  `step_fn` is a supervised train step constructed from `model`, `loss`,
  and `optimizer`.

  `model` must be an Axon struct, a valid defn container
  of Axon structs, or a `{init_fn, apply_fn}`-tuple where `init_fn` is
  an arity-2 function which initializes the model state and `apply_fn` is
  an arity-2 function which applies the forward pass of the model. The forward
  pass of the model must return a map with keys `:prediction` and `:state`
  representing the model's prediction and updated state for layers which
  aggregate state during training.

  `loss` must be an atom which matches a function in `Axon.Losses`, a list
  of `{loss, weight}` tuples representing a basic weighted loss function
  for multi-output models, an arity-2 function `loss(y_true, y_pred)`, or an
  arity-3 function `loss(y_true, y_pred, x)` which also receives the batch
  inputs, for a loss that needs something from the batch besides the targets,
  such as a per-sample weight carried under its own input key.

  You can also pass an objective function of the form
  `objective(forward_fn, model_state, inputs, targets) :: {loss, output}`.
  See the objective function examples below.

  `optimizer` must be an atom matching the name of a valid optimizer in `Polaris.Optimizers`,
  or a `{init_fn, update_fn}` tuple where `init_fn` is an arity-1 function which
  initializes the optimizer state from the model parameters and `update_fn` is an
  arity-3 function that receives `(gradient, optimizer_state, model_parameters)` and
  scales gradient updates with respect to input parameters, optimizer state, and gradients.
  The `update_fn` returns `{scaled_updates, optimizer_state}`, which can then be applied to
  the model through `model_parameters = Axon.Update.apply_updates(model_parameters, scaled_updates)`.
  See `Polaris.Updates` for more information on building optimizers.

  Parameter constraints declared with the `:constraint` option of `Axon.param/3`
  or attached with `Axon.ModelState.constrain/3` are applied to the
  parameters produced by every optimizer update. An update skipped by
  built-in dynamic loss scaling leaves the parameters as they were.

  The step state is initialized in the types a step produces from it: the loss
  accumulator takes the type of the loss, and optimizer state which an optimizer
  initializes in f32 but updates in a wider type (for example Adam moments with
  f64 parameters) starts in that wider type. This keeps the step state a fixed
  point in shape and type, which `run/4` relies on when it compiles the step
  function.

  With built-in dynamic loss scaling, non-finite gradients retain the previous
  trainable parameters and optimizer state. The optimizer still computes a
  candidate update. Initialize the full optimizer state in `init_fn` and keep
  its structure, metadata, tensor types and axes stable. If the compiled step
  cannot return the previous state on overflow, it raises a runtime error.

  ## Objective functions

  An objective can run several forward passes or read parameters directly.
  It receives the following arguments:

    * `forward_fn` is the model's forward function in training mode, the
      same function `Axon.build/2` returns with `mode: :train` (or the
      `apply_fn` of a `{init_fn, apply_fn}` model). You never need to build
      the model yourself.

    * `model_state` is the `%Axon.ModelState{}` being trained. The step
      differentiates `loss` with respect to it, so any parameter you read
      from `model_state.data` inside the objective is differentiated too.
      Frozen parameters are excluded from the update.

    * `inputs` and `targets` are the current batch.

  Return `{loss, output}` where:

    * `loss` must be a scalar tensor. It is the unscaled loss; the step
      applies loss scaling around the objective.

    * `output` must be a map with `:prediction` and `:state` keys, exactly
      what `forward_fn` returns in training mode. `:prediction` becomes
      `y_pred` in the step state for metrics and `:state` is the updated
      state of stateful layers such as batch normalization. When the
      objective runs the model more than once, return whichever output you
      want to be treated as the prediction.

  For example, an objective which adds an L2 penalty on a kernel to the loss:

      objective = fn forward_fn, model_state, inputs, targets ->
        %{prediction: y_pred} = output = forward_fn.(model_state, inputs)
        penalty = model_state.data["dense_0"]["kernel"] |> Nx.pow(2) |> Nx.sum()
        loss = Axon.Losses.mean_squared_error(targets, y_pred, reduction: :mean)
        {Nx.add(loss, Nx.multiply(1.0e-3, penalty)), output}
      end

      {init_fn, step_fn} = Axon.Loop.train_step(model, objective, :sgd)

  Or one which runs the model twice and compares the two predictions:

      objective = fn forward_fn, model_state, %{"input" => anchor, "positive" => positive}, _targets ->
        %{prediction: anchor_embedding} = output = forward_fn.(model_state, anchor)
        %{prediction: positive_embedding} = forward_fn.(model_state, positive)
        loss = Nx.mean(Nx.pow(Nx.subtract(anchor_embedding, positive_embedding), 2))
        {loss, output}
      end

  Objectives run inside the compiled step, so anonymous objectives must use
  `Nx` functions on tensors (`Nx.add/2` rather than `+`), or be written as
  `defn` functions.

  ## Options

    * `:seed` - seed to use when constructing models. Seed controls random initialization
      of model parameters. Defaults to no seed which constructs a random seed for you at
      model build time.

    * `:loss_scale` - type of loss-scaling to use, if any. Loss-scaling is necessary when
      doing mixed precision training for numerical stability. Defaults to `:identity` or
      no loss-scaling.

    * `:keep_gradients?` - whether to keep the gradients computed on each
      iteration in the step state under the `:gradients` key. The gradients
      have the same structure as `Axon.ModelState.trainable_parameters/1`
      and are the unscaled gradients passed to the optimizer, before any
      optimizer transformations such as clipping. Keeping them costs an extra
      parameter-sized buffer per iteration. Defaults to `false`.

    * `:validate_inputs` - forwarded to `Axon.build/2`. Set to `false` to treat
      the shapes declared in `Axon.input/2` as hints. Defaults to `true`.
  """
  def train_step(model, loss, optimizer, opts \\ []) do
    {objective, _metric} = build_objective(loss)
    build_train_step(model, objective, optimizer, opts)
  end

  defp build_train_step(model, objective, optimizer, opts) do
    opts =
      Keyword.validate!(opts, [
        :seed,
        :validate_inputs,
        loss_scale: :identity,
        keep_gradients?: false
      ])

    loss_scale = opts[:loss_scale] || :identity
    keep_gradients? = opts[:keep_gradients?]

    unless is_boolean(keep_gradients?) do
      raise ArgumentError,
            "expected :keep_gradients? to be a boolean, got: #{inspect(keep_gradients?)}"
    end

    {init_model_fn, forward_model_fn} =
      build_model_fns(model, :train, Keyword.take(opts, [:seed, :validate_inputs]))

    {init_optimizer_fn, update_optimizer_fn} = build_optimizer_fns(optimizer)
    {init_loss_scale, scale_loss, unscale_grads} = build_loss_scale_fns(loss_scale)

    # `select_update` is applied only by the step itself. Type inference needs
    # just the candidate update, and tracing the overflow selection inside
    # init is very slow.
    step_body = fn {inp, tar}, state, select_update ->
      %{
        i: i,
        loss_scale_state: loss_scale_state,
        model_state: model_state,
        optimizer_state: optimizer_state,
        loss: loss
      } = state

      {{model_out, _scaled_loss, batch_loss}, gradients} =
        Nx.Defn.value_and_grad(
          model_state,
          fn model_state ->
            {loss, output} = run_objective!(objective, forward_model_fn, model_state, inp, tar)
            {output, scale_loss.(loss, loss_scale_state), loss}
          end,
          &elem(&1, 1)
        )

      trainable_parameters = Axon.ModelState.trainable_parameters(model_state)
      gradients = Axon.ModelState.trainable_parameters(gradients)

      {gradients, new_loss_scale_state} =
        unscale_grads.(gradients, loss_scale_state)

      {updates, new_optimizer_state} =
        update_optimizer_fn.(gradients, optimizer_state, trainable_parameters)

      # Projected before the overflow selection, so that a skipped update
      # keeps the previous parameters exactly.
      updated_parameters =
        trainable_parameters
        |> Polaris.Updates.apply_updates(updates)
        |> constrain_parameters(model_state)

      {updated_parameters, new_optimizer_state} =
        select_update.(
          gradients,
          new_loss_scale_state,
          {updated_parameters, new_optimizer_state},
          {trainable_parameters, optimizer_state}
        )

      %{prediction: preds, state: updated_state} = model_out

      {count, state} = Map.pop(state, :epoch_iteration, i)

      new_loss =
        loss
        |> Nx.multiply(count)
        |> Nx.add(batch_loss)
        |> Nx.divide(Nx.add(count, 1))

      # A non-finite loss from the previous epoch must not survive a reset.
      new_loss = Nx.select(Nx.equal(count, 0), batch_loss, new_loss)

      new_model_state = Axon.ModelState.update(model_state, updated_parameters, updated_state)

      next = %{
        state
        | i: Nx.add(i, 1),
          x: inp,
          y_true: tar,
          y_pred: preds,
          loss: new_loss,
          model_state: new_model_state,
          optimizer_state: new_optimizer_state,
          loss_scale_state: new_loss_scale_state
      }

      if keep_gradients? do
        Map.put(next, :gradients, gradients)
      else
        Map.delete(next, :gradients)
      end
    end

    init_fn = fn
      {inp, tar}, %{} = init_model_state ->
        model_state = init_model_fn.(inp, init_model_state)
        trainable_parameters = Axon.ModelState.trainable_parameters(model_state)

        optimizer_state = init_optimizer_fn.(trainable_parameters)
        loss_scale_state = init_loss_scale.()

        state = %{
          i: Nx.u64(0),
          x: zeros_like(inp),
          y_true: zeros_like(tar),
          y_pred: nil,
          loss: Nx.tensor(0.0),
          model_state: model_state,
          optimizer_state: optimizer_state,
          loss_scale_state: loss_scale_state
        }

        # The loop compiles the step against this state as a template, so the
        # step must return it with the same shapes and types. Nothing here can
        # know those types up front: the loss takes the type of the model
        # output and targets, and optimizers initialize their state in f32
        # whatever the parameter type (Polaris does), which then promotes on
        # the first update with f64 gradients. Tracing one step reads the
        # types the step actually produces. It also gives us the shape of
        # the objective's prediction, which can differ from the model output.
        # Only the template is kept, so the traced step is never lowered.
        candidate = fn _, _, updated, _ -> updated end
        next = step_body.({inp, tar}, state, candidate)
        state = widen_like(%{state | y_pred: zeros_like(next.y_pred)}, next)

        if keep_gradients? do
          Map.put(state, :gradients, zeros_like(next.gradients))
        else
          state
        end

      data, state ->
        raise_bad_training_inputs!(data, state)
    end

    step_fn = fn
      {inp, tar}, %{} = state ->
        step_body.({inp, tar}, state, &maybe_skip_update/4)

      data, state ->
        raise_bad_training_inputs!(data, state)
    end

    {
      Nx.Defn.jit(init_fn, on_conflict: :reuse),
      Nx.Defn.jit(step_fn, on_conflict: :reuse)
    }
  end

  defp constrain_parameters(parameters, %{constraints: constraints})
       when constraints == %{},
       do: parameters

  defp constrain_parameters(parameters, model_state) do
    model_state
    |> Axon.ModelState.update(parameters)
    |> Axon.ModelState.apply_constraints()
    |> Axon.ModelState.trainable_parameters()
  end

  # Initialization only takes wider float types from the traced step. Any other
  # change a custom optimizer makes, such as creating its state on the first
  # step or narrowing a type, keeps the initial value, so manual and
  # `strict?: false` loops still work and dynamic loss scaling still sees the
  # state as changing.
  defp widen_like(state, next) do
    Map.new(state, fn {key, value} -> {key, widen_entry(value, Map.fetch!(next, key))} end)
  end

  defp widen_entry(value, next) do
    if structure(value) == structure(next) do
      leaves = Nx.Defn.Composite.flatten_list([next])

      {value, []} =
        Nx.Defn.Composite.traverse(value, leaves, fn tensor, [leaf | rest] ->
          {widen(tensor, Nx.type(leaf)), rest}
        end)

      value
    else
      value
    end
  end

  defp structure(container), do: Nx.Defn.Composite.traverse(container, fn _ -> 0 end)

  defp widen(tensor, type) do
    case Nx.type(tensor) do
      {kind, _} = current when kind in [:f, :bf, :c] ->
        if Nx.Type.merge(current, type) == type, do: Nx.as_type(tensor, type), else: tensor

      _ ->
        tensor
    end
  end

  defp maybe_skip_update(
         gradients,
         %{
           counter: %Nx.Tensor{
             data: %Nx.Defn.Expr{
               op: :metadata,
               args: [_, %{axon_loss_scale: {gradients, finite?}}]
             }
           }
         },
         updated,
         previous
       ) do
    # Optimizers can return numbers or tensors captured outside the trace.
    updated = Nx.Defn.Composite.traverse(updated, &Nx.Defn.Expr.tensor/1)

    if update_template(updated) === update_template(previous) do
      deep_merge(updated, previous, &Nx.select(finite?, &1, &2))
    else
      require_finite_update(finite?, updated)
    end
  end

  defp maybe_skip_update(_gradients, _scale_state, updated, _previous), do: updated

  # Compare kept container metadata and all tensor axes and types. Donation
  # only describes ownership of the input buffer, not the output value.
  defp update_template(state) do
    Nx.Defn.Composite.traverse(state, &%{Nx.to_template(&1) | donatable?: false})
  end

  # A compiled step has one fixed output structure. An optimizer may still
  # create its state lazily on a finite first step.
  defnp require_finite_update(finite?, updated) do
    if finite? do
      updated
    else
      # Match the output types without evaluating vectorized updates on the error path.
      placeholders = deep_new(updated, fn t -> Nx.as_type(0, Nx.type(t)) end)

      io_call(placeholders, fn _ ->
        raise "cannot skip an overflowing update with a changing state. " <>
                "Keep the structure, metadata, tensor types and axes stable " <>
                "and initialize the full optimizer state in init_fn"
      end)
    end
  end

  defp run_objective!(objective_fn, forward_fn, model_state, inputs, targets) do
    case objective_fn.(forward_fn, model_state, inputs, targets) do
      {loss, %{prediction: _, state: _} = output} ->
        check_loss_output!(loss)
        {loss, output}

      other ->
        raise ArgumentError,
              "objective function must return a 2-tuple of {loss, output} where" <>
                " output is a map with :prediction and :state keys, such as the map" <>
                " returned by the model's forward function in training mode, got: " <>
                inspect(other)
    end
  end

  defp raise_bad_training_inputs!(data, state) do
    raise ArgumentError,
          "invalid arguments given to train-step initialization," <>
            " this usually happens when you pass invalid parameters" <>
            " to Axon.Loop.run with a loop constructed using Axon.Loop.trainer" <>
            " or Axon.Loop.evaluator, supervised training and evaluation loops" <>
            " expect a stream or enumerable of inputs" <>
            " of the form {x_train, y_train} where x_train and y_train" <>
            " are batches of tensors, you must also provide an initial model" <>
            " state such as an empty map: Axon.Loop.run(loop, data, %{}), got" <>
            " input data: #{inspect(data)} and initial model state: " <>
            " #{inspect(state)}"
  end

  @doc """
  Creates a supervised evaluation step from a model and model state.

  This function is intended for more fine-grained control over the loop
  creation process. It returns a tuple of `{init_fn, step_fn}` where
  `init_fn` returns an initial step state and `step_fn` performs a
  single evaluation step.
  """
  def eval_step(model) do
    {_, forward_model_fn} = build_model_fns(model, :inference, [])

    init_fn = fn
      {inp, tar}, state ->
        # Traces the forward pass for its shape and type only, see the
        # equivalent call in train_step/3
        output = forward_model_fn.(state, inp)

        %{
          model_state: state,
          x: zeros_like(inp),
          y_true: zeros_like(tar),
          y_pred: zeros_like(output)
        }

      data, state ->
        raise_bad_training_inputs!(data, state)
    end

    step_fn = fn
      {inp, tar}, %{model_state: model_state} ->
        %{
          model_state: model_state,
          x: inp,
          y_true: tar,
          y_pred: forward_model_fn.(model_state, inp)
        }

      data, state ->
        raise_bad_training_inputs!(data, state)
    end

    # Pass on_conflict: :reuse as we want someone to jit it on top
    {
      Nx.Defn.jit(init_fn, on_conflict: :reuse),
      Nx.Defn.jit(step_fn, on_conflict: :reuse)
    }
  end

  ## Loop Factories

  @doc """
  Creates a loop from `step_fn` and an optional `init_fn`.

  `step_fn` is an arity-2 function which takes a batch and state
  and returns an updated step state:

      defn batch_step(batch, step_state) do
        step_state + 1
      end

  `init_fn` by default is an identity function which forwards its
  initial arguments as the model state. You should define a custom
  initialization function if you require a different behavior:

      defn init_step_state(state) do
        Map.merge(%{foo: 1}, state)
      end

  You may use `state` in conjunction with initialization functions in
  `init_fn`. For example, `train_step/3` uses initial state as initial
  model parameters to allow initializing models from partial parameterizations.

  `step_batch/2` and `init_step_state/1` are typically called from
  within `Nx.Defn.jit/3`. While JIT-compilation will work with anonymous functions,
  `def`, and `defn`, it is recommended that you use the stricter `defn` to define
  both functions in order to avoid bugs or cryptic errors.
  """
  def loop(step_fn, init_fn \\ &default_init/2)
      when is_function(step_fn, 2) and is_function(init_fn, 2) do
    %Loop{
      init: init_fn,
      step: step_fn
    }
  end

  defp default_init(_data, state), do: state

  @doc """
  Creates a supervised training loop from a model, loss function,
  and optimizer.

  This function is useful for training models on most standard supervised
  learning tasks. It assumes data consists of tuples of input-target pairs,
  e.g. `[{x0, y0}, {x1, y1}, ..., {xN, yN}]` where `x0` and `y0` are batched
  tensors or containers of batched tensors.

  It defines an initialization function which first initializes model state
  using the given model and then initializes optimizer state using the initial
  model state. The step function uses a differentiable objective function
  defined with respect to the model parameters, input data, and target data
  using the given loss function. It then updates model parameters using the
  given optimizer in order to minimize loss with respect to the model parameters.

  `model` must be an Axon struct, a valid defn container
  of Axon structs, or a `{init_fn, apply_fn}`-tuple where `init_fn` is
  an arity-2 function which initializes the model state and `apply_fn` is
  an arity-2 function which applies the forward pass of the model.

  `loss` must be an atom which matches a function in `Axon.Losses`, a list
  of `{loss, weight}` tuples representing a basic weighted loss function
  for multi-output models, an arity-2 function `loss(y_true, y_pred)`, or an
  arity-3 function `loss(y_true, y_pred, x)` which also receives the batch
  inputs, for a loss that needs something from the batch besides the targets,
  such as a per-sample weight carried under its own input key. Built-in
  losses expect the targets to have exactly the same shape as the model
  prediction, and every loss function must return a scalar; the
  training step raises with the offending shapes otherwise. To train
  `:categorical_cross_entropy` on integer class labels, one-hot encode the
  targets or pass
  `&Axon.Losses.categorical_cross_entropy(&1, &2, sparse: true, reduction: :mean)`
  as a custom loss.

  You can also pass an objective function of the form
  `objective(forward_fn, model_state, inputs, targets) :: {loss, output}`.
  See `train_step/4` for the contract. Objective losses are tracked during
  training only. Use `metric/5` to register metrics for validation.

  `optimizer` must be an atom matching the name of a valid optimizer in `Polaris.Optimizers`,
  or a `{init_fn, update_fn}` tuple where `init_fn` is an arity-1 function which
  initializes the optimizer state from attached parameters and `update_fn` is an
  arity-3 function which scales gradient updates with respect to input parameters,
  optimizer state, and gradients. See `Polaris.Updates` for more information on building
  optimizers.

  This function creates a step function which outputs a map consisting of the following
  fields for `step_state`:

      %{
        x: tensor() | container(tensor()), # Batch inputs for use in metrics
        y_pred: tensor() | container(tensor()), # Model predictions for use in metrics
        y_true: tensor() | container(tensor()), # True labels for use in metrics
        loss: tensor(), # Running average of loss over epoch
        model_state: container(tensor()), # Model parameters and state
        optimizer_state: container(tensor()), # Optimizer state associated with each parameter
        gradients: container(tensor()) # Only when keep_gradients?: true
      }

  `Axon.Loop.run/4` returns the final `%Axon.Loop.State{}`, so you can extract the
  trained model state from the loop's step state:

      %Axon.Loop.State{step_state: %{model_state: trained_model_state}} =
        model
        |> Axon.Loop.trainer(:binary_cross_entropy, :adam)
        |> Axon.Loop.run(data)

  ## Examples

  ### Basic usage

      data = Stream.zip(input, target)

      model = Axon.input("input", shape: {nil, 32}) |> Axon.dense(1, activation: :sigmoid)

      model
      |> Axon.Loop.trainer(:binary_cross_entropy, :adam)
      |> Axon.Loop.run(data)

  ### Customizing Optimizer

      model
      |> Axon.Loop.trainer(:binary_cross_entropy, Polaris.Optimizers.adam(learning_rate: 0.05))
      |> Axon.Loop.run(data)

  ### Custom loss

      loss_fn = fn y_true, y_pred -> Nx.mean(Nx.abs(Nx.subtract(y_true, y_pred))) end

      model
      |> Axon.Loop.trainer(loss_fn, Polaris.Optimizers.rmsprop(learning_rate: 0.01))
      |> Axon.Loop.run(data)

  ### Multiple objectives with multi-output model

      model =
        Axon.container({Axon.input("input_0", shape: {nil, 1}), Axon.input("input_1", shape: {nil, 2})})

      loss_weights = [mean_squared_error: 0.5, mean_absolute_error: 0.5]

      model
      |> Axon.Loop.trainer(loss_weights, :sgd)
      |> Axon.Loop.run(data)

  ### Parameter constraints

  Constraints declared with the `:constraint` option of `Axon.param/3`, or
  attached to the initial model state with `Axon.ModelState.constrain/3`, are
  applied after every optimizer update:

      {init_fn, _} = Axon.build(model)
      model_state = init_fn.(template, Axon.ModelState.empty())

      model_state =
        Axon.ModelState.constrain(
          model_state,
          &match?([_, "kernel"], &1),
          Axon.Constraints.max_norm(max: 2.0)
        )

      model
      |> Axon.Loop.trainer(:mean_squared_error, :sgd)
      |> Axon.Loop.run(data, model_state)

  ### Inspecting gradients

  With `keep_gradients?: true` the gradients of each batch are kept in the
  step state under `:gradients`, so metrics and event handlers can read them.
  Note the metric transform is the list `[:gradients]`, which passes the
  gradient container as the single argument to the metric function:

      grad_norm = fn grads ->
        grads
        |> Nx.Defn.Composite.reduce(Nx.tensor(0.0), fn g, acc -> Nx.add(acc, Nx.sum(Nx.pow(g, 2))) end)
        |> Nx.sqrt()
      end

      model
      |> Axon.Loop.trainer(:mean_squared_error, :adam, keep_gradients?: true)
      |> Axon.Loop.metric(grad_norm, "gradient norm", :running_average, [:gradients])
      |> Axon.Loop.handle_event(:iteration_completed, fn state ->
        IO.inspect(state.step_state.gradients["dense_0"]["kernel"], label: "kernel gradient")
        {:continue, state}
      end)
      |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 5)

  When resuming with `from_state/2`, the new trainer controls gradient retention.
  Enabling it initializes missing gradients to zeros until the first new batch.
  Disabling it discards any gradients saved in the checkpoint.

  ## Options

    * `:log` - training loss and metric log interval, in iterations. Every
      `:log` iterations the loop writes a line of the form
      `Epoch: 0, Iteration: 50, loss: 0.1234567` to standard output. Set to 0
      to silence training logs. Defaults to 50

    * `:seed` - seed to use when constructing models. Seed controls random initialization
      of model parameters. Defaults to no seed which constructs a random seed for you at
      model build time.

    * `:loss_scale` - type of loss-scaling to use, if any. Loss-scaling is necessary when
      doing mixed precision training for numerical stability. Defaults to `:identity` or
      no loss-scaling.

    * `:keep_gradients?` - whether to keep the gradients computed on each
      iteration in the step state under the `:gradients` key. The gradients
      have the same structure as `Axon.ModelState.trainable_parameters/1`
      and are the unscaled gradients passed to the optimizer, before any
      optimizer transformations such as clipping. Keeping them costs an extra
      parameter-sized buffer per iteration. Defaults to `false`.

    * `:validate_inputs` - forwarded to `Axon.build/2`. Set to `false` to treat
      the shapes declared in `Axon.input/2` as hints. Defaults to `true`.
  """
  def trainer(model, loss, optimizer, opts \\ []) do
    opts =
      Keyword.validate!(opts, [
        :seed,
        :loss_scale,
        :validate_inputs,
        keep_gradients?: false,
        log: 50
      ])

    {objective, loss_fn} = build_objective(loss)
    step_opts = Keyword.take(opts, [:loss_scale, :seed, :validate_inputs, :keep_gradients?])
    {init_fn, step_fn} = build_train_step(model, objective, optimizer, step_opts)
    log_interval = opts[:log] || 50
    loop = %Loop{loop(step_fn, init_fn) | keep_gradients?: opts[:keep_gradients?]}

    loop =
      if loss_fn do
        metric(loop, loss_fn, "loss", :running_average, [:y_true, :y_pred, :x])
      else
        # build_batch_fn reads this loss directly from the training step.
        %Loop{loop | metrics: %{"loss" => {nil, :training_only}}}
      end

    if log_interval > 0 do
      loop
      |> handle_event(:iteration_completed, &log_training/1, every: {:epoch, log_interval})
      |> log(fn _ -> "\n" end, event: :epoch_completed)
    else
      loop
    end
  end

  defp format_metric({name, val}) do
    {type, _} = val.type

    unless Nx.size(val) == 1 do
      raise ArgumentError,
            "metric value is not a scalar, this may happen if you forget" <>
              " to specify a reduction such as mean or sum in a metric or" <>
              " loss function, if this is a loss function, try adding" <>
              " `reduction: :mean` as an option"
    end

    case type do
      t when t in [:s, :u] -> "#{name}: #{Nx.to_number(val)}"
      :f -> "#{name}: #{float_format(~c"~.7f", Nx.to_number(val))}"
      :bf -> "#{name}: #{float_format(~c"~.3f", Nx.to_number(val))}"
      _ -> "#{name}: unsupported type of metric #{inspect(type)}"
    end
  end

  defp float_format(_format, :nan), do: "NaN"
  defp float_format(_format, :infinity), do: "Inf"
  defp float_format(_format, :neg_infinity), do: "-Inf"
  defp float_format(format, val) when is_float(val), do: :io_lib.format(format, [val])

  defp supervised_log_message_fn(state, log_epochs \\ true) do
    %State{metrics: metrics, epoch: epoch, iteration: iter} = state

    metrics =
      metrics
      |> Enum.map(&format_metric/1)
      |> Enum.join(" ")

    if log_epochs do
      "\rEpoch: #{Nx.to_number(epoch)}, Iteration: #{Nx.to_number(iter)}, #{metrics}"
    else
      "\rIteration: #{Nx.to_number(iter)}, #{metrics}"
    end
  end

  @doc """
  Creates a supervised evaluator from a model.

  An evaluator can be used for things such as testing and validation of models
  after or during training. It assumes `model` is an Axon struct, container of
  structs, or a tuple of `init` / `apply` functions. `model_state` must be a
  container usable from within `model`.

  The evaluator returns a step state of the form:

      %{
        x: inputs,
        y_true: labels,
        y_pred: predictions
      }

  Such that you can attach any number of supervised metrics to the evaluation
  loop:

      model
      |> Axon.Loop.evaluator()
      |> Axon.Loop.metric("Accuracy", :accuracy)

  You must pass a compatible trained model state to `Axon.Loop.run/4` when using
  supervised evaluation loops. For example, if you've binded the result of a training
  run to `trained_model_state`, you can run the trained model through an evaluation
  run like this:

      model
      |> Axon.Loop.evaluator()
      |> Axon.Loop.run(data, trained_model_state, compiler: EXLA)

  `Axon.Loop.run/4` returns the final `%Axon.Loop.State{}`. The accumulated metrics
  are available in the `:metrics` field, keyed by epoch:

      %Axon.Loop.State{metrics: %{0 => metrics}} =
        model
        |> Axon.Loop.evaluator()
        |> Axon.Loop.run(data, trained_model_state, compiler: EXLA)

  The evaluator logs `Iteration: N, <metrics>` as it runs; an evaluation loop
  runs a single pass over the data so no epoch is printed.
  """
  def evaluator(model) do
    {init_fn, step_fn} = eval_step(model)

    loop(step_fn, init_fn)
    |> handle_event(:iteration_completed, &log_evaluation/1)
  end

  @doc """
  Adds a metric of the given name to the loop.

  A metric is a function which tracks or measures some value with respect
  to values in the step state. For example, when training classification
  models, it's common to track the model's accuracy during training:

      loop
      |> Axon.Loop.metric(:accuracy, "Accuracy")

  By default, metrics assume a supervised learning task and extract the fields
  `[:y_true, :y_pred]` from the step state. If you wish to work on a different
  value, you can use a transform. A transform is a list of keys to extract from
  the step state, or a function which returns a flattened list of values to pass
  to the given metric function. Values received from transforms are passed to the
  given metric using:

      value = transform.(step_state)
      apply(metric, value)

  Thus, even if you want your metric to work on a container, your transform
  must return a list.

  `metric` must be an atom which matches the name of a metric in `Axon.Metrics`, or
  an arbitrary function which returns a tensor or container.

  `name` must be a string or atom used to store the computed metric in the loop
  state. If names conflict, the last attached metric will take precedence:

      loop
      |> Axon.Loop.metric(:mean_squared_error, "Error") # Will be overwritten
      |> Axon.Loop.metric(:mean_absolute_error, "Error") # Will be used

  By default, metrics keep a running average of the metric calculation. You can
  override this behavior by changing `accumulate`:

      loop
      |> Axon.Loop.metric(:true_negatives, "tn", :running_sum)

  Accumulation function can be one of the accumulation combinators in Axon.Metrics
  or an arity-3 function of the form: `accumulate(acc, obs, i) :: new_acc`. The
  accumulator starts from zero. In a JIT-compiled strict loop the zero has the
  type of the accumulated value, so a metric over f64 tensors accumulates in f64.
  """
  def metric(
        %Loop{metrics: metric_fns} = loop,
        metric,
        name \\ nil,
        accumulate \\ :running_average,
        transform_or_fields \\ [:y_true, :y_pred]
      ) do
    name =
      case name do
        nil ->
          if is_atom(metric) do
            Atom.to_string(metric)
          else
            raise ArgumentError, "must provide name if using a custom metric"
          end

        name ->
          name
      end

    case metric_fns do
      %{^name => _} ->
        Logger.warning(
          "Metric #{name} declared twice in loop. Original metric will be overridden."
        )

      _ ->
        :ok
    end

    metric_fn = build_metric_fn(metric, accumulate, transform_or_fields)
    # For internal use we keep the raw metric as well as the compiled metric
    # function
    %Loop{loop | metrics: Map.put(metric_fns, name, {metric_fn, metric})}
  end

  @doc """
  Adds a handler function to the loop which will be triggered on `event`
  with an optional filter.

  Events take place at different points during loop execution. The default
  events are:

      events = [
        :started,             # After loop state initialization
        :epoch_started,       # On epoch start
        :iteration_started,   # On iteration start
        :iteration_completed, # On iteration complete
        :epoch_completed,     # On epoch complete
        :epoch_halted,        # On epoch halt, if early halted
      ]

  Generally, event handlers are side-effecting operations which provide some
  sort of inspection into the loop's progress. It's important to note that
  if you define multiple handlers to be triggered on the same event, they
  will execute in order from when they were attached to the training
  loop:

      loop
      |> Axon.Loop.handle_event(:epoch_started, &normalize_step_state/1) # executes first
      |> Axon.Loop.handle_event(:epoch_started, &log_step_state/1) # executes second

  Thus, if you have separate handlers which alter or depend on loop state,
  you need to ensure they are ordered correctly, or combined into a single
  event handler for maximum control over execution.

  `event` must be an atom representing the event to trigger `handler` or a
  list of atoms indicating `handler` should be triggered on multiple events.
  `event` may be `:all` which indicates the handler should be triggered on
  every event during loop processing.

  `handler` must be an arity-1 function which takes as input loop state and
  returns `{status, state}`, where `status` is an atom with one of the following
  values:

      :continue   # Continue epoch, continue looping
      :halt_epoch # Halt the epoch, continue looping
      :halt_loop  # Halt looping

  `filter` is an atom representing a valid filter predicate, a keyword of
  predicate-value pairs, or a function which takes loop state and returns
  a `true`, indicating the handler should run, or `false`, indicating the
  handler should not run. Valid predicates are:

      :always # Always trigger event
      :once   # Trigger on first event firing

  Valid predicate-value pairs are:

      every: N # Trigger every `N` event
      only: N # Trigger on `N` event

  **Warning: If you modify the step state in an event handler, it will trigger
  potentially excessive recompilation and result in significant additional overhead
  during loop execution.**
  """
  def handle_event(%Loop{handlers: handle_fns} = loop, event, handler, filter \\ :always) do
    filter = build_filter_fn(filter)

    handle_fns =
      case event do
        [_ | _] = events ->
          Enum.reduce(events, handle_fns, &add_event_handler(&1, &2, {handler, filter}))

        :all ->
          Enum.reduce(@default_events, handle_fns, &add_event_handler(&1, &2, {handler, filter}))

        event when is_atom(event) ->
          add_event_handler(event, handle_fns, {handler, filter})
      end

    %Loop{loop | handlers: handle_fns}
  end

  @doc false
  @deprecated "handle/4 is deprecated, use handle_event/4 instead"
  def handle(%Loop{} = loop, event, handler, filter \\ :always) do
    handle_event(loop, event, handler, filter)
  end

  @doc """
  Adds a handler function which logs the given message produced
  by `message_fn` to the given IO device every `event` satisfying
  `filter`.

  In most cases, this is useful for inspecting the contents of
  the loop state at intermediate stages. For example, the default
  `trainer` loop factory attaches IO logging of epoch, iteration, loss
  and metrics.

  It's also possible to log loop state to files by changing the
  given IO device. By default, the IO device is `:stdio`.

  `message_fn` should take the loop state and return a binary
  representing the message to be written to the IO device.
  """
  def log(%Loop{} = loop, message_fn, opts \\ []) when is_function(message_fn, 1) do
    opts = Keyword.validate!(opts, event: :iteration_completed, filter: :always, device: :stdio)
    event = opts[:event] || :iteration_completed
    filter = opts[:filter] || :always
    device = opts[:device] || :stdio

    handle_event(loop, event, &write_log(&1, message_fn, device), filter)
  end

  defp log_training(state), do: write_log(state, &supervised_log_message_fn/1, :stdio)
  defp log_evaluation(state), do: write_log(state, &supervised_log_message_fn(&1, false), :stdio)

  defp write_log(state, message_fn, device) do
    try do
      msg = message_fn.(state)
      IO.write(device, msg)
      {:continue, state}
    rescue
      error ->
        Logger.error(
          "Error on Axon.Loop.log/5 callback: " <>
            Exception.format(:error, error, __STACKTRACE__)
        )

        {:halt_loop, state}
    end
  end

  @doc """
  Adds a handler function which tests the performance of `model`
  against the given validation set.

  An objective's training loss cannot be recomputed from evaluator outputs,
  so it is excluded. Explicit metrics retain their transforms and accumulators.

  This handler assumes the loop state matches the state initialized
  in a supervised training loop. Typically, you'd call this immediately
  after creating a supervised training loop:

      model
      |> Axon.Loop.trainer(:mean_squared_error, :sgd)
      |> Axon.Loop.validate(model, validation_data)

  Please note that you must pass the same (or an equivalent) model
  into this method so it can be used during the validation loop. The
  metrics which are computed are those which are present BEFORE the
  validation handler was added to the loop. For the following loop:

      model
      |> Axon.Loop.trainer(:mean_squared_error, :sgd)
      |> Axon.Loop.metric(:mean_absolute_error)
      |> Axon.Loop.validate(model, validation_data)
      |> Axon.Loop.metric(:binary_cross_entropy)

  only `:mean_absolute_error` will be computed at validation time.

  The returned loop state is altered to contain validation
  metrics for use in later handlers such as early stopping and model
  checkpoints. Since the order of execution of event handlers is in
  the same order they are declared in the training loop, you MUST call
  this method before any other handler which expects or may use
  validation metrics.

  By default the validation loop runs after every epoch; however, you
  can customize it by overriding the default event and event filters:

      model
      |> Axon.Loop.trainer(:mean_squared_error, :sgd)
      |> Axon.Loop.metric(:mean_absolute_error)
      |> Axon.Loop.validate(model, validation_data, event: :iteration_completed, filter: [every: 10_000])
      |> Axon.Loop.metric(:binary_cross_entropy)
  """
  def validate(
        %Loop{metrics: metric_fns} = loop,
        model,
        validation_data,
        opts \\ []
      ) do
    opts = Keyword.validate!(opts, event: :epoch_completed, filter: :always)
    event = opts[:event] || :epoch_completed
    filter = opts[:filter] || :always
    evaluator = evaluator(model)
    metric_fns = Map.reject(metric_fns, fn {_, {_, metric}} -> metric == :training_only end)

    validation_loop = fn %State{metrics: metrics, step_state: step_state} = state ->
      %{model_state: model_state} = step_state

      # The evaluator reuses the loop's metrics as they were declared, with
      # their accumulators and transforms, rather than re-registering the raw
      # metric functions with the defaults.
      %State{metrics: %{0 => validation_metrics}} =
        %Loop{evaluator | metrics: metric_fns}
        |> run(validation_data, model_state)

      metrics =
        validation_metrics
        |> Map.new(fn {k, v} ->
          {"validation_#{k}", v}
        end)
        |> Map.merge(metrics, fn _, _, v -> v end)

      {:continue, %{state | metrics: metrics}}
    end

    handle_event(loop, event, validation_loop, filter)
  end

  @doc """
  Adds a handler function which monitors the given metric
  and fires some action when the given metric meets some
  criteria.

  This function is a generalization of handlers such as
  `Axon.Loop.reduce_lr_on_plateau/3` and `Axon.Loop.early_stop/3`.

  You must specify a metric to monitor that is present in
  the state metrics. This handler will then monitor the value
  of the metric at the specified intervals and fire the specified
  function if the criteria is met.

  You must also specify a name for the monitor attached to the
  given metric. This will be used to store metadata associated
  with the monitor.

  The common case of monitor is to track improvement of metrics
  and take action if metrics haven't improved after a certain number
  of events. However, you can also set a monitor up to trigger if
  a metric hits some criteria (such as a threshold) by passing a
  custom monitoring mode.

  ## Options

    * `:event` - event to fire handler on. Defaults to `:epoch_completed`.

    * `:filter` - event filter to attach to handler. Defaults to `:always`.

    * `:patience` - number of given events to wait for improvement. Defaults
      to `3`.

    * `:mode` - whether given metric is being minimized or maximized. One of
      `:min`, `:max` or an arity-1 function which returns `true` or `false`.
      Defaults to `:min`.
  """
  def monitor(%Loop{} = loop, metric, fun, name, opts \\ []) do
    opts =
      Keyword.validate!(opts, event: :epoch_completed, filter: :always, mode: :max, patience: 3)

    event = opts[:event] || :epoch_completed
    filter = opts[:filter] || :always
    mode = opts[:mode] || :min
    patience = opts[:patience] || 3

    handle_event(loop, event, &monitor_impl(&1, metric, fun, name, mode, patience), filter)
  end

  defp monitor_impl(
         %State{metrics: metrics, handler_metadata: handler_meta} = state,
         monitor,
         fun,
         name,
         mode,
         patience
       ) do
    unless Map.has_key?(metrics, monitor) do
      raise ArgumentError,
            "invalid metric to monitor, key #{inspect(monitor)} not present in metrics"
    end

    cur_criteria_value = metrics[monitor]

    {prev_criteria_value, since_last_improvement} =
      case handler_meta[name] do
        nil ->
          {nil, 0}

        meta ->
          {meta[monitor], meta[:since_last_improvement]}
      end

    improved? =
      case mode do
        :min ->
          prev_criteria_value == nil or
            Nx.to_number(Nx.less(cur_criteria_value, prev_criteria_value)) == 1

        :max ->
          prev_criteria_value == nil or
            Nx.to_number(Nx.greater(cur_criteria_value, prev_criteria_value)) == 1

        fun when is_function(fun, 1) ->
          fun.(cur_criteria_value)
      end

    over_patience? = since_last_improvement >= patience

    cond do
      improved? ->
        default = %{monitor => cur_criteria_value, :since_last_improvement => 0}

        updated_handler_meta =
          Map.update(handler_meta, name, default, fn meta ->
            meta
            |> Map.update(monitor, cur_criteria_value, fn _ -> cur_criteria_value end)
            |> Map.update(:since_last_improvement, 0, fn _ -> 0 end)
          end)

        {:continue, %{state | handler_metadata: updated_handler_meta}}

      not over_patience? ->
        default = %{monitor => prev_criteria_value, :since_last_improvement => 0}

        updated_handler_meta =
          Map.update(handler_meta, name, default, fn meta ->
            Map.update(meta, :since_last_improvement, 0, fn x -> x + 1 end)
          end)

        {:continue, %{state | handler_metadata: updated_handler_meta}}

      true ->
        {status, state} = fun.(state)
        default = %{monitor => cur_criteria_value, :since_last_improvement => 0}
        updated_handler_meta = Map.put(handler_meta, name, default)
        {status, %{state | handler_metadata: updated_handler_meta}}
    end
  end

  @doc """
  Adds a handler function which saves loop checkpoints on a given
  event, optionally with metric-based criteria.

  By default, loop checkpoints will be saved at the end of every
  epoch in the current working directory under the `checkpoint/`
  path. Checkpoints are serialized representations of loop state
  obtained from `Axon.Loop.serialize_state/2`. Serialization
  options will be forwarded to `Axon.Loop.serialize_state/2`.

  You can customize checkpoint events by passing `:event` and `:filter`
  options:

      loop
      |> Axon.Loop.checkpoint(event: :iteration_completed, filter: [every: 50])

  Checkpoints are saved under the `checkpoint/` directory with a pattern
  of `checkpoint_{epoch}_{iteration}.ckpt`. You can customize the path and pattern
  with the `:path` and `:file_pattern` options:

      my_file_pattern =
        fn %Axon.Loop.State{epoch: epoch, iteration: iter} ->
          "checkpoint_\#{epoch}_\#{iter}"
        end

      loop
      |> Axon.Loop.checkpoint(path: "my_checkpoints", file_pattern: my_file_pattern)

  If you'd like to only save checkpoints based on some metric criteria,
  you can specify the `:criteria` option. `:criteria` must be a valid key
  in metrics:

      loop
      |> Axon.Loop.checkpoint(criteria: "validation_loss")

  The default criteria mode is `:min`, meaning the min score metric will
  be considered "best" when deciding to save on a given event. Valid modes
  are `:min` and `:max`:

      loop
      |> Axon.Loop.checkpoint(criteria: "validation_accuracy", mode: :max)

  ## Options

    * `:event` - event to fire handler on. Defaults to `:epoch_completed`.

    * `:filter` - event filter to attach to handler. Defaults to `:always`.

    * `:patience` - number of given events to wait for improvement. Defaults
      to `3`.

    * `:mode` - whether given metric is being minimized or maximized. One of
      `:min`, `:max` or an arity-1 function which returns `true` or `false`.
      Defaults to `:min`.

    * `:path` - path to directory to save checkpoints. Defaults to `checkpoint`

    * `:file_pattern` - arity-1 function which returns a string file pattern
      based on the current loop state. Defaults to saving checkpoints to files
      `checkpoint_\#{epoch}_\#{iteration}.ckpt`.
  """
  def checkpoint(%Loop{} = loop, opts \\ []) do
    opts =
      Keyword.validate!(opts, [
        :criteria,
        event: :epoch_completed,
        filter: :always,
        path: "checkpoint",
        file_pattern: &default_checkpoint_file/1,
        patience: 3,
        mode: :min
      ])

    {criteria, opts} = Keyword.pop(opts, :criteria)
    {event, opts} = Keyword.pop!(opts, :event)
    {filter, opts} = Keyword.pop!(opts, :filter)
    {path, opts} = Keyword.pop!(opts, :path)
    {file_pattern, opts} = Keyword.pop!(opts, :file_pattern)
    {patience, opts} = Keyword.pop!(opts, :patience)
    {mode, serialize_opts} = Keyword.pop!(opts, :mode)

    checkpoint_fun = &checkpoint_impl(&1, path, file_pattern, serialize_opts)

    if criteria do
      monitor(loop, criteria, checkpoint_fun, :checkpoint,
        mode: mode,
        event: event,
        filter: filter,
        patience: patience
      )
    else
      handle_event(loop, event, checkpoint_fun, filter)
    end
  end

  defp default_checkpoint_file(%State{epoch: epoch, iteration: step}),
    do: "checkpoint_#{epoch}_#{step}.ckpt"

  defp checkpoint_impl(%State{} = state, path, file_pattern, serialize_opts) do
    serialized_state = serialize_state(state, serialize_opts)

    filename = Path.join([path, file_pattern.(state)])
    dirname = Path.dirname(filename)
    File.mkdir_p!(dirname)
    File.write!(filename, serialized_state)

    {:continue, state}
  end

  @doc """
  Adds a handler function which halts a loop if the given
  metric does not improve between events.

  By default, this will run after each epoch and track the
  improvement of a given metric.

  You must specify a metric to monitor and the metric must
  be present in the loop state. Typically, this will be
  a validation metric:

      model
      |> Axon.Loop.trainer(loss, optim)
      |> Axon.Loop.metric(:accuracy)
      |> Axon.Loop.validate(val_data)
      |> Axon.Loop.early_stop("validation_accuracy")

  It's important to remember that handlers are executed in the
  order they are added to the loop. For example, if you'd like
  to checkpoint a loop after every epoch and use early stopping,
  most likely you want to add the checkpoint handler before
  the early stopping handler:

      model
      |> Axon.Loop.trainer(loss, optim)
      |> Axon.Loop.metric(:accuracy)
      |> Axon.Loop.checkpoint()
      |> Axon.Loop.early_stop("accuracy")

  That will ensure checkpoint is always fired, even if the loop
  exited early.
  """
  def early_stop(%Loop{} = loop, monitor, opts \\ []) do
    event = opts[:event] || :epoch_completed
    filter = opts[:filter] || :always
    patience = opts[:patience] || 3
    mode = opts[:mode] || :min

    early_stop_fn = fn state -> {:halt_loop, state} end

    monitor(loop, monitor, early_stop_fn, :early_stop,
      event: event,
      filter: filter,
      patience: patience,
      mode: mode
    )
  end

  @doc """
  Adds a handler function which reduces the learning rate by
  the given factor if the given metric does not improve between
  events.

  By default, this will run after each epoch and track the
  improvement of a given metric.

  You must specify a metric to monitor and the metric must
  be present in the loop state. Typically, this will be
  a validation metric:

      model
      |> Axon.Loop.trainer(loss, optim)
      |> Axon.Loop.metric(:accuracy)
      |> Axon.Loop.validate(model, val_data)
      |> Axon.Loop.reduce_lr_on_plateau("accuracy", mode: :max)

  ## Options

    * `:event` - event to fire handler on. Defaults to `:epoch_completed`.

    * `:filter` - event filter to attach to handler. Defaults to `:always`.

    * `:patience` - number of given events to wait for improvement. Defaults
      to `3`.

    * `:mode` - whether given metric is being minimized or maximized. Defaults
      to `:min`.

    * `:factor` - factor to decrease learning rate by. Defaults to `0.1`.
  """
  def reduce_lr_on_plateau(%Loop{} = loop, monitor, opts \\ []) do
    event = opts[:event] || :epoch_completed
    filter = opts[:filter] || :always
    patience = opts[:patience] || 3
    mode = opts[:mode] || :min
    factor = opts[:factor] || 0.1

    reduce_lr_fn = fn %State{step_state: step_state} = state ->
      unless Map.has_key?(step_state, :optimizer_state) do
        raise ArgumentError,
              "given loop state is not a supervised training loop, key `:optimizer_state`" <>
                " was not present in the given step state"
      end

      # TODO: This is a strong assumption
      %{scale: current_lr} = elem(step_state[:optimizer_state], 0)

      updated_lr = Nx.multiply(current_lr, factor)

      updated_optimizer_state = put_elem(step_state[:optimizer_state], 0, %{scale: updated_lr})

      updated_step_state = %{step_state | optimizer_state: updated_optimizer_state}

      {:continue, %{state | step_state: updated_step_state}}
    end

    monitor(loop, monitor, reduce_lr_fn, :reduce_lr,
      event: event,
      filter: filter,
      mode: mode,
      patience: patience
    )
  end

  @compile {:no_warn_undefined, Kino.VegaLite}

  @doc """
  Adds a handler function which updates a `Kino.VegaLite` plot.

  By default, this will run after every iteration.

  You must specify a plot to push to and a metric to track. The `:x` axis will be the iteration count, labeled `"step"`. The metric must match the name given to the `:y` axis in your `VegaLite` plot:

      plot =
        Vl.new()
        |> Vl.mark(:line)
        |> Vl.encode_field(:x, "step", type: :quantitative)
        |> Vl.encode_field(:y, "loss", type: :quantitative)
        |> Kino.VegaLite.new()
        |> Kino.render()

      model
      |> Axon.Loop.trainer(loss, optim)
      |> Axon.Loop.kino_vega_lite_plot(plot, "loss")

  ## Options

    * `:event` - event to fire handler on. Defaults to `:iteration_completed`.

    * `:filter` - event filter to attach to handler. Defaults to `:always`.
  """
  def kino_vega_lite_plot(loop, plot, metric, opts \\ []) do
    assert_kino_vega_lite!("plot/5")

    opts = Keyword.validate!(opts, event: :iteration_completed, filter: :always)

    handle_event(
      loop,
      opts[:event],
      fn %{
           metrics: metrics,
           handler_metadata: handler_metadata
         } = state ->
        unless Map.has_key?(metrics, metric) do
          raise ArgumentError,
                "invalid metric to plot, key #{inspect(metric)} not present in metrics"
        end

        plot_metadata_key = "plot_#{metric}"
        plot_metadata = Map.get(handler_metadata, plot_metadata_key, %{})

        {iteration, plot_metadata} = absolute_iteration(plot_metadata)

        Kino.VegaLite.push(plot, %{
          "step" => iteration,
          metric => Nx.to_number(metrics[metric])
        })

        next_handler_metadata = Map.put(handler_metadata, plot_metadata_key, plot_metadata)

        {:continue, %{state | handler_metadata: next_handler_metadata}}
      end,
      opts[:filter]
    )
  end

  defp absolute_iteration(plot_metadata) do
    case plot_metadata do
      %{"absolute_iteration" => iteration} ->
        {iteration, Map.put(plot_metadata, "absolute_iteration", iteration + 1)}

      %{} ->
        {0, %{"absolute_iteration" => 1}}
    end
  end

  defp assert_kino_vega_lite!(fn_name) do
    unless Code.ensure_loaded?(Kino.VegaLite) do
      raise RuntimeError, """
      #{fn_name} depends on the :kino_vega_lite package.

      You can install it by adding

          {:kino_vega_lite, "~> 0.1.7"}

      to your dependency list.
      """
    end
  end

  @doc """
  Attaches `state` to the given loop in order to resume looping
  from a previous state.

  It's important to note that a loop's attached state takes precedence
  over defined initialization functions. Given initialization function:

      defn init_state(), do: %{foo: 1, bar: 2}

  And an attached state:

      state = %State{step_state: %{foo: 2, bar: 3}}

  `init_state/0` will never execute, and instead the initial step state
  of `%{foo: 2, bar: 3}` will be used.
  """
  def from_state(%Loop{} = loop, %State{epoch_snapshot?: true} = state) do
    # A stream exposes the completed epoch, while run/4 resumes at the next one.
    next = %{
      state
      | epoch: state.epoch + 1,
        iteration: 0,
        metrics: %{state.epoch => state.metrics},
        status: nil,
        epoch_snapshot?: false
    }

    from_state(loop, next)
  end

  def from_state(%Loop{} = loop, %State{} = state) do
    %{loop | attached_state: state}
  end

  @doc """
  Serializes loop state to a binary for saving and loading
  loop from previous states.

  You can consider the serialized state to be a checkpoint of
  all state at a given iteration and epoch.

  By default, the step state is serialized using `Nx.serialize/2`;
  however, this behavior can be changed if step state is an application
  specific container. For example, if you introduce your own data
  structure into step_state, `Nx.serialize/2` will not be sufficient
  for serialization - you must pass custom serialization as an option
  with `:serialize_step_state`.

  Additional `opts` controls serialization options such as compression.
  It is forwarded to `:erlang.term_to_binary/2`.
  """
  def serialize_state(%State{} = state, opts \\ []) do
    {serialize_step_state_fn, opts} = Keyword.pop(opts, :serialize_step_state, &Nx.serialize/2)
    serialized_step_state = serialize_step_state_fn.(state.step_state, opts)
    serialized_metrics = Nx.serialize(state.metrics, opts)
    state_map = Map.from_struct(state)
    state_map = %{state_map | step_state: serialized_step_state, metrics: serialized_metrics}
    :erlang.term_to_binary({@file_version, state_map}, opts)
  end

  @doc """
  Deserializes loop state from a binary.

  It is the opposite of `Axon.Loop.serialize_state/2`.

  By default, the step state is deserialized using `Nx.deserialize/2`;
  however, this behavior can be changed if step state is an application
  specific container. For example, if you introduce your own data
  structure into step_state and you customized the serialization logic,
  `Nx.deserialize/2` will not be sufficient for deserialization. - you
  must pass custom logic with `:deserialize_step_state`.
  """
  def deserialize_state(serialized, opts \\ []) do
    {deserialize_step_state_fn, opts} =
      Keyword.pop(opts, :deserialize_step_state, &Nx.deserialize/2)

    {1, state_map} = :erlang.binary_to_term(serialized, [:safe | opts])
    step_state = deserialize_step_state_fn.(state_map.step_state, opts)
    metrics = Nx.deserialize(state_map.metrics, opts)
    state_map = %{state_map | step_state: step_state, metrics: metrics}
    struct!(Axon.Loop.State, state_map)
  end

  @doc """
  Returns a lazy stream of completed epochs as `Axon.Loop.State` snapshots.

      loop
      |> Axon.Loop.stream(train_data)
      |> Enum.take(10)

  Each enumeration initializes the loop on demand. By default `:epochs` is
  `:infinity`. Pass a non-negative integer to bound the number of attempted
  epochs. A consumer such as `Enum.take/2` bounds only the number emitted.
  If every epoch is skipped, an unbounded stream never yields a value.

  Each snapshot has the zero-based `:epoch` just completed, the accumulated
  `:step_state`, and only that epoch's `:metrics` and `:times`. Pass a snapshot
  to `from_state/2` to resume at the next epoch.

  An epoch halted with `:halt_epoch` is skipped. A `:halt_loop` from an
  `:epoch_completed` handler emits that epoch with `status: :halted` and
  ends the stream. A halt before completion ends it without a partial epoch.

  Other options are as in `run/4`, except that `donate_state?: true` is
  unsupported because later steps could invalidate earlier snapshots.
  """
  def stream(loop, data, init_state \\ %{}, opts \\ []) do
    loop_stream(loop, data, init_state, opts, :stream)
  end

  @doc """
  Runs the given loop on data with the given options.

  `loop` must be a valid Axon.Loop struct built from one of the
  loop factories provided in this module.

  `data` must be an Enumerable or Stream which yields batches of
  data on each iteration.

  It returns the final `%Axon.Loop.State{}`. Values of interest, such as
  the trained model state, can be extracted from the returned state:

      %Axon.Loop.State{step_state: %{model_state: trained_model_state}} =
        Axon.Loop.run(loop, data)

  ## Options

    * `:epochs` - max epochs to run loop for. Must be a non-negative integer
      or `:infinity`. Defaults to `1`. An infinite run requires a handler to halt it.

    * `:iterations` - max iterations to run each epoch. Must be non-negative
      integer. Defaults to `-1` or no max iterations.

    * `:jit_compile?` - whether or not to JIT compile initialization and step
      functions. JIT compilation must be used for gradient computations. Defaults
      to true.

    * `:garbage_collect` - whether or not to garbage collect after
      each loop iteration. This may prevent OOMs, but it will slow down training.

    * `:strict?` - whether or not to compile step functions strictly. When set,
      the step function is compiled once for the shape and type of the first batch
      and the loop raises if any later batch differs (for example a smaller final
      batch). Set to `false` to recompile for every new batch shape instead.
      Defaults to `true`.

    * `:force_garbage_collection?` - whether or not to force garbage collection after each
      iteration. This may help avoid OOMs when training large models, but it will slow
      training down.

    * `:fuse` - set to `true` to run up to 32 batches per device computation,
      or pass a positive integer for the chunk size. Defaults to `false`.
      See the section on fused loops below.

    * `:donate_state?` - whether or not to donate the buffers backing the loop's
      step state to the step function on each iteration. See the section below.
      Defaults to `false`.

    * `:debug` - run loop in debug mode to trace loop progress. Defaults to
      false.

  Additional options are forwarded to `Nx.Defn.jit` as JIT-options. If no JIT
  options are set, the default options set with `Nx.Defn.default_options` are
  used.

  ## Fused loops

  Fusion groups consecutive batches into a single device-side loop. It can
  reduce dispatch overhead for small models at the cost of holding a chunk
  of batches in memory. A short final chunk is padded with copies of its
  last batch for compilation and transfer. Only real batches are processed.

      Axon.Loop.run(loop, data, Axon.ModelState.empty(), compiler: EXLA, fuse: 8)

  Fusion requires JIT compilation. Batches in a chunk must have matching
  container structures, shapes and types. The step state and accumulated
  metrics must keep the same shapes and types through the device loop.

  Built-in progress logs are emitted after each chunk. Epoch handlers run
  normally. If you attach a custom `:iteration_started` or
  `:iteration_completed` handler, the loop runs one batch at a time so
  handlers see the full state, can change metrics and can halt exactly.

  ## Buffer donation

  A training step consumes the model state and optimizer state of the previous
  iteration and produces new ones of exactly the same shape. Without donation
  the compiler must allocate memory for the new buffers while the old ones are
  still live, which roughly doubles the memory needed to hold parameters and
  optimizer state. Setting `:donate_state?` marks those tensors with
  `Nx.donatable/1`, which lets supporting compilers such as EXLA write the new
  values into the old buffers instead:

      Axon.Loop.run(loop, data, %{}, epochs: 10, donate_state?: true)

  Only the `:model_state`, `:optimizer_state`, and `:loss_scale_state` entries
  of the step state are donated. Predictions, targets, and metrics are left
  alone because the step function does not read them back, and a donated buffer
  must be one the step function actually consumes.

  Donation invalidates the donated buffers, so it must only be used when the
  loop owns its step state exclusively:

    * The tensors passed as `init_state` must not be used again after the loop
      runs. This matters for fine-tuning, where the model state being trained
      is one the caller already had a reference to.

    * Event handlers must not hold on to tensors from a previous iteration's
      step state. Reading `state.step_state` inside a handler is fine, that is
      the state which was just produced, but stashing its tensors and reading
      them back on a later iteration is not.

    * Loops run from inside a handler, such as the evaluation loop added by
      `validate/4`, borrow the training loop's model state and must not donate
      it. They do not, because `:donate_state?` defaults to `false` and applies
      only to the `run/4` call it is given to.

  Donation is a hint. Compilers which do not implement it, such as
  `Nx.Defn.Evaluator`, ignore the mark and the loop behaves as it did before.
  """
  def run(loop, data, init_state \\ %{}, opts \\ []) do
    loop |> loop_stream(data, init_state, opts, :run) |> Enum.fetch!(0)
  end

  defp loop_stream(loop, data, init_state, opts, mode) do
    default_epochs =
      if mode == :stream do
        :infinity
      else
        1
      end

    {max_epochs, opts} = Keyword.pop(opts, :epochs, default_epochs)

    unless max_epochs == :infinity or (is_integer(max_epochs) and max_epochs >= 0) do
      raise ArgumentError,
            "expected :epochs to be a non-negative integer or :infinity, got #{inspect(max_epochs)}"
    end

    {max_iterations, opts} = Keyword.pop(opts, :iterations, -1)
    {jit_compile?, opts} = Keyword.pop(opts, :jit_compile?, true)
    {strict?, opts} = Keyword.pop(opts, :strict?, true)
    {donate_state?, opts} = Keyword.pop(opts, :donate_state?, false)
    {fuse, opts} = Keyword.pop(opts, :fuse, false)
    {force_garbage_collection?, jit_opts} = Keyword.pop(opts, :force_garbage_collection?, false)
    debug? = Keyword.get(jit_opts, :debug, false)

    if jit_opts != [] do
      Logger.debug("Forwarding options: #{inspect(jit_opts)} to JIT compiler")
    end

    if mode == :stream and donate_state? do
      raise ArgumentError, "donate_state?: true would invalidate earlier stream snapshots"
    end

    config = %{
      mode: mode,
      handlers: loop.handlers,
      data: data,
      debug?: debug?,
      gc?: force_garbage_collection?,
      donate?: donate_state?,
      chunk_size: fusion_size(fuse, jit_compile?, loop.handlers)
    }

    # Both modes share the epoch transitions. Only run/4 emits a single final state.
    Stream.resource(
      fn ->
        init_epochs(
          loop,
          config,
          init_state,
          max_epochs,
          max_iterations,
          jit_compile?,
          strict?,
          jit_opts
        )
      end,
      &next_epoch/1,
      fn _ -> :ok end
    )
  end

  defp init_epochs(
         loop,
         config,
         init_state,
         max_epochs,
         max_iterations,
         jit_compile?,
         strict?,
         jit_opts
       ) do
    %{data: data, debug?: debug?} = config

    sample_data =
      case Enum.take(data, 1) do
        [sample_data | _] ->
          sample_data

        [] ->
          raise ArgumentError,
                "Axon.Loop.run received empty dataset, this can happen" <>
                  " if you've built a stream and accidentally filtered" <>
                  " out every value, your dataset must have at least one" <>
                  " entry"
      end

    if debug? do
      Logger.debug("Axon.Loop started initializing loop state")
    end

    {time, loop_state} =
      :timer.tc(fn ->
        init_loop_state(
          loop,
          sample_data,
          init_state,
          max_epochs,
          max_iterations,
          jit_compile?,
          jit_opts
        )
      end)

    if debug? do
      Logger.debug("Axon.Loop finished initializing loop state in #{us_to_ms(time)}ms")
    end

    zeros = Map.new(loop.metrics, fn {k, _} -> {k, Nx.tensor(0, type: :f32)} end)
    # Only run/4 collects a history. A stream can run indefinitely.
    history =
      if config.mode == :run do
        loop_state.metrics
      end

    state = %{loop_state | metrics: zeros, status: nil}
    cache = {:non_compiled, build_batch_fn(loop), jit_compile?, strict?, jit_opts}

    acc = %{
      config: config,
      cache: cache,
      zeros: zeros,
      history: history,
      state: state,
      limit: state.max_epoch
    }

    case fire_event(:started, config.handlers, state, debug?) do
      {:continue, state} -> %{acc | state: state}
      {_, state} -> {:finish, acc, state, :halted}
    end
  end

  defp next_epoch(:stop), do: {:halt, :stop}

  defp next_epoch({:finish, acc, state, status}), do: finish(acc, state, status)

  defp next_epoch(%{state: state, limit: limit} = acc)
       when is_integer(limit) and state.epoch >= limit do
    finish(acc, state, :completed)
  end

  defp next_epoch(%{config: config, state: state} = acc) do
    case fire_event(:epoch_started, config.handlers, state, config.debug?) do
      {:halt_epoch, state} ->
        halt_epoch(acc, state)

      {:halt_loop, state} ->
        finish(acc, state, :halted)

      {:continue, state} ->
        if config.debug? do
          Logger.debug("Axon.Loop started running epoch #{state.epoch}")
        end

        {time, {status, cache, state}} =
          :timer.tc(&run_epoch/8, [
            acc.cache,
            config.handlers,
            state,
            config.data,
            config.debug?,
            config.gc?,
            config.donate?,
            config.chunk_size
          ])

        if config.debug? do
          Logger.debug("Axon.Loop finished running epoch in #{us_to_ms(time)} ms")
        end

        acc = %{acc | cache: cache}

        case status do
          :halt_epoch -> halt_epoch(acc, state)
          :halt_loop -> finish(acc, state, :halted)
          :continue -> complete_epoch(acc, state, time)
        end
    end
  end

  defp complete_epoch(%{config: config} = acc, state, time) do
    times =
      if config.mode == :run do
        Map.put(state.times, state.epoch, time)
      else
        %{state.epoch => time}
      end

    case fire_event(:epoch_completed, config.handlers, %{state | times: times}, config.debug?) do
      {:halt_epoch, state} ->
        halt_epoch(acc, state)

      {status, state} ->
        acc = remember_epoch(acc, state)

        case status do
          :continue ->
            {snapshot(acc, state), advance_epoch(acc, state)}

          :halt_loop ->
            {snapshot(acc, %{state | status: :halted}), {:finish, acc, state, :halted}}
        end
    end
  end

  defp remember_epoch(%{history: nil} = acc, _state), do: acc

  defp remember_epoch(acc, state),
    do: %{acc | history: Map.put(acc.history, state.epoch, state.metrics)}

  defp snapshot(%{history: nil}, state), do: [%{state | epoch_snapshot?: true}]
  defp snapshot(_, _), do: []

  defp advance_epoch(acc, state) do
    zeros = typed_zeros(acc.cache, acc.zeros)
    %{acc | state: %{state | epoch: state.epoch + 1, iteration: 0, metrics: zeros}}
  end

  defp halt_epoch(%{config: config} = acc, state) do
    case fire_event(:epoch_halted, config.handlers, state, config.debug?) do
      {:halt_loop, state} -> finish(acc, state, :halted)
      {:halt_epoch, state} -> {[], advance_epoch(remember_epoch(acc, state), state)}
      {:continue, state} -> {[], advance_epoch(acc, state)}
    end
  end

  defp finish(%{history: nil}, _, _), do: {:halt, :stop}

  defp finish(acc, %State{} = state, status) do
    history =
      case acc.limit do
        :infinity ->
          acc.history

        limit ->
          zeros = typed_zeros(acc.cache, acc.zeros)
          Enum.reduce(state.epoch..(limit - 1)//1, acc.history, &Map.put_new(&2, &1, zeros))
      end

    step_state = maybe_clear_donatable_marks(state.step_state, acc.config.donate?)
    {[%State{state | step_state: step_state, metrics: history, status: status}], :stop}
  end

  defp init_loop_state(
         loop,
         sample_data,
         init_state,
         max_epochs,
         max_iterations,
         jit_compile?,
         jit_opts
       ) do
    case loop.attached_state do
      %State{step_state: step_state} = state ->
        # Older supervised checkpoints lack :x. Restore it before strict compilation
        # so the second batch has the same state structure as the first.
        step_state =
          case {step_state, sample_data} do
            {%{model_state: _, y_true: _, y_pred: _}, {inputs, _}}
            when not is_map_key(step_state, :x) ->
              Map.put(step_state, :x, zeros_like(inputs))

            _ ->
              step_state
          end

        # A trainer may resume with a different retention setting. Match the
        # compiled input structure before the first batch, without changing
        # custom loops that own their own :gradients key.
        step_state =
          case loop.keep_gradients? do
            true when not is_map_key(step_state, :gradients) ->
              # Trace with the restored parameters. Mixed precision gradients
              # can have a different type from their corresponding parameters.
              infer = fn batch, state -> zeros_like(loop.step.(batch, state).gradients) end
              gradients = maybe_jit(infer, [sample_data, step_state], true, jit_opts)
              Map.put(step_state, :gradients, gradients)

            false ->
              Map.delete(step_state, :gradients)

            _ ->
              step_state
          end

        limit =
          case max_epochs do
            :infinity -> :infinity
            count -> count + state.epoch
          end

        %{state | max_epoch: limit, step_state: step_state}

      nil ->
        step_state = maybe_jit(loop.init, [sample_data, init_state], jit_compile?, jit_opts)

        %State{
          epoch: 0,
          max_epoch: max_epochs,
          iteration: 0,
          max_iteration: max_iterations,
          step_state: step_state,
          metrics: %{},
          times: %{}
        }
    end
  end

  defp fusion_size(false, _, _), do: nil

  defp fusion_size(_, false, _) do
    raise ArgumentError, "cannot fuse a loop with jit_compile?: false"
  end

  defp fusion_size(fuse, true, handlers) do
    size = Fused.chunk_size!(fuse)
    # Only the built-in progress handlers are safe to replay after a chunk.
    # Other handlers may need to change the very next step.
    if handlers.iteration_started == [] and
         Enum.all?(handlers.iteration_completed, fn {handler, _} ->
           handler in [&log_training/1, &log_evaluation/1]
         end) do
      size
    end
  end

  # A restored checkpoint can already be at the iteration limit.
  defp run_epoch(cache, _, %{iteration: i, max_iteration: max} = state, _, _, _, _, _)
       when max > 0 and i >= max do
    {:continue, cache, state}
  end

  defp run_epoch(cache, handlers, state, data, debug?, gc?, donate?, size)
       when is_integer(size) do
    data =
      if state.max_iteration > 0 do
        Stream.take(data, state.max_iteration - state.iteration)
      else
        data
      end

    record? = handlers.iteration_completed != []

    initial = {:continue, cache, state}

    FusedBatches.reduce_while(data, size, initial, fn batches, {_, cache, state} ->
      stacked = FusedBatches.stack(batches, size)
      count = length(batches)
      step_state = maybe_donate_step_state(state.step_state, donate?)
      counters = {Nx.tensor(state.iteration), Nx.tensor(count)}

      {fun, template, zeros, metrics} =
        case cache do
          {:non_compiled, batch_fn, _, strict?, opts} ->
            {zeros, metrics} = prepare_metrics(batch_fn, hd(batches), state, opts)
            chunk_fn = Fused.build_chunk_fn(batch_fn, record?, size)

            if strict? do
              args = [step_state, metrics, stacked, counters]
              compiled = Nx.Defn.compile(chunk_fn, args, opts)
              {compiled, Nx.to_template(hd(batches)), zeros, metrics}
            else
              {Nx.Defn.jit(chunk_fn, opts), nil, zeros, metrics}
            end

          {:compiled, fun, template, zeros} ->
            check_batch_compatible!(template, hd(batches), state.epoch, state.iteration)
            {fun, template, zeros, state.metrics}
        end

      {step_state, metrics, log} = fun.(step_state, metrics, stacked, counters)
      cache = {:compiled, fun, template, zeros}
      state = %{state | step_state: step_state, metrics: metrics}

      if gc? do
        :erlang.garbage_collect()
      end

      case finish_chunk(state, count, log, handlers, debug?) do
        {:continue, state} -> {:cont, {:continue, cache, state}}
        {status, state} -> {:halt, {status, cache, state}}
      end
    end)
  end

  defp run_epoch(
         batch_fn,
         handler_fns,
         loop_state,
         data,
         debug?,
         force_garbage_collection?,
         donate_state?,
         nil
       ) do
    Enum.reduce_while(data, {:continue, batch_fn, loop_state}, fn data, {_, batch_fn, state} ->
      case fire_event(:iteration_started, handler_fns, state, debug?) do
        {:halt_epoch, state} ->
          {:halt, {:halt_epoch, batch_fn, state}}

        {:halt_loop, state} ->
          {:halt, {:halt_loop, batch_fn, state}}

        {:continue, state} ->
          %State{
            epoch: epoch,
            iteration: iters,
            max_iteration: max_iters,
            step_state: step_state,
            metrics: metrics
          } = state

          # The step state we hold is dead as soon as the step function returns
          # a new one, so its buffers can back the new state instead of new ones
          # being allocated. The marks must be applied before the strict compile
          # below, since Nx requires the compile-time templates and the runtime
          # arguments to agree on what is donated.
          step_state = maybe_donate_step_state(step_state, donate_state?)

          {batch_fn, batch_template, zeros, metrics} =
            case batch_fn do
              {:non_compiled, batch_fn, jit_compile?, strict?, jit_opts} ->
                cond do
                  jit_compile? and strict? ->
                    {zeros, metrics} = prepare_metrics(batch_fn, data, state, jit_opts)

                    compiled =
                      Nx.Defn.compile(batch_fn, [data, iters, step_state, metrics], jit_opts)

                    {compiled, Nx.to_template(data), zeros, metrics}

                  jit_compile? ->
                    {Nx.Defn.jit(batch_fn, jit_opts), nil, nil, metrics}

                  true ->
                    {batch_fn, nil, nil, metrics}
                end

              {:compiled, batch_fn, batch_template, zeros} ->
                check_batch_compatible!(batch_template, data, epoch, iters)
                {batch_fn, batch_template, zeros, metrics}
            end

          if debug? do
            Logger.debug("Axon.Loop started batch step execution")
          end

          {time, {new_step_state, new_metrics}} =
            :timer.tc(fn -> batch_fn.(data, iters, step_state, metrics) end)

          if debug? do
            Logger.debug("Axon.Loop finished batch step execution in #{us_to_ms(time)}ms")
          end

          batch_fn = {:compiled, batch_fn, batch_template, zeros}
          state = %{state | step_state: new_step_state, metrics: new_metrics}

          case fire_event(:iteration_completed, handler_fns, state, debug?) do
            {:halt_epoch, state} ->
              {:halt, {:halt_epoch, batch_fn, state}}

            {:halt_loop, state} ->
              {:halt, {:halt_loop, batch_fn, state}}

            {:continue, state} ->
              if force_garbage_collection? do
                :erlang.garbage_collect()
              end

              state = %{state | iteration: iters + 1}

              if max_iterations_reached?(max_iters, iters) do
                {:halt, {:continue, batch_fn, state}}
              else
                {:cont, {:continue, batch_fn, state}}
              end
          end
      end
    end)
  end

  defp prepare_metrics(batch_fn, batch, state, opts) do
    zeros = infer_metrics(batch_fn, batch, state.iteration, state.step_state, state.metrics, opts)

    # Preserve values set by epoch handlers while matching the device loop's types.
    metrics =
      Map.new(zeros, fn {key, zero} ->
        {key, zero |> Nx.add(state.metrics[key]) |> Nx.as_type(Nx.type(zero))}
      end)

    {zeros, metrics}
  end

  defp finish_chunk(state, count, _log, %{iteration_completed: []}, _) do
    bump = fn counts -> %{counts | total: counts.total + count, epoch: counts.epoch + count} end

    counts =
      state.event_counts
      |> Map.update!(:iteration_started, bump)
      |> Map.update!(:iteration_completed, bump)

    {:continue, %{state | event_counts: counts, iteration: state.iteration + count}}
  end

  defp finish_chunk(state, count, log, handlers, debug?) do
    log = Nx.backend_transfer(log, Nx.BinaryBackend)
    metrics = state.metrics

    Enum.reduce_while(0..(count - 1), {:continue, state}, fn i, {_, state} ->
      state = update_counts(state, :iteration_started)
      snapshot = Nx.Defn.Composite.traverse(log, & &1[i])

      case fire_event(:iteration_completed, handlers, %{state | metrics: snapshot}, debug?) do
        {:continue, state} ->
          {:cont, {:continue, %{state | iteration: state.iteration + 1, metrics: metrics}}}

        {status, state} ->
          {:halt, {status, %{state | metrics: metrics}}}
      end
    end)
  end

  # Entries of the step state which a step function threads through unchanged
  # in shape and type, and which it always reads. Everything else in the step
  # state is either overwritten without being read, like `:y_pred`, or too small
  # to be worth donating, like `:i`.
  @donatable_step_state_keys [:model_state, :optimizer_state, :loss_scale_state]

  # The step function is compiled once, for the first batch, when strict?: true.
  # Nx raises on a later batch of a different shape, but only says which
  # argument position disagreed with the template; report the batch and the
  # fix instead. Nx.compatible?/2 is the same per-leaf predicate the compiled
  # function applies, so this never rejects a batch Nx would have accepted.
  defp check_batch_compatible!(nil, _data, _epoch, _iteration), do: :ok

  defp check_batch_compatible!(template, data, epoch, iteration) do
    unless Nx.compatible?(template, data) do
      raise ArgumentError, """
      batch #{iteration} of epoch #{epoch} does not have the same shape and type as the batch \
      the loop was compiled for.

      Compiled for:

      #{inspect(template)}

      Got:

      #{inspect(Nx.to_template(data))}

      Every batch must have the same shape and type when Axon.Loop.run/4 runs with \
      strict?: true (the default), because the step function is compiled once for the \
      first batch. This usually happens when the last batch of a dataset is smaller than \
      the others. Drop the partial batch (for example with Nx.to_batched/3 and \
      leftover: :discard), pad it to the full batch size, or pass strict?: false to \
      Axon.Loop.run/4 to recompile the step function for every new batch shape.
      """
    end
  end

  defp maybe_donate_step_state(step_state, false), do: step_state

  defp maybe_donate_step_state(%{} = step_state, true) when not is_struct(step_state) do
    Enum.reduce(@donatable_step_state_keys, step_state, fn key, step_state ->
      case step_state do
        %{^key => value} -> %{step_state | key => Nx.donatable(value)}
        %{} -> step_state
      end
    end)
  end

  defp maybe_donate_step_state(step_state, true), do: step_state

  # A donated argument the step function returns as-is keeps its mark, so the
  # final state must be swept before it is handed to the caller. Otherwise the
  # mark would follow the caller out of the loop and donate buffers they never
  # offered on their next `Nx.Defn.jit` call.
  defp maybe_clear_donatable_marks(step_state, false), do: step_state

  defp maybe_clear_donatable_marks(step_state, true) do
    Nx.Defn.Composite.traverse(step_state, fn
      %Nx.Tensor{donatable?: true} = tensor -> %{tensor | donatable?: false}
      tensor -> tensor
    end)
  end

  defp max_iterations_reached?(max_iters, iters) do
    iters >= max_iters - 1 and max_iters > 0
  end

  # Adds an event handler to the map of handler funs by prepending handler
  # to the existing handler funs. Because we prepend here, we must reverse
  # handler funs in fire_event.
  # TODO(seanmor5): Custom events
  defp add_event_handler(event, handle_fns, handler) do
    Map.update!(handle_fns, event, fn event_funs -> [handler | event_funs] end)
  end

  # Fires event `event` using handler_fns associated with the event. We
  # must reverse handler funs in order to enforce order that handlers are
  # attached to the loop.
  # TODO(seanmor5): Custom events
  defp fire_event(event, handler_fns, state, debug?) do
    state = update_counts(state, event)

    handler_fns[event]
    |> Enum.reverse()
    |> Enum.reduce_while({:continue, state}, fn {handler, filter}, {_, state} ->
      if debug? do
        Logger.debug("Axon.Loop fired event #{inspect(event)}")
      end

      if filter.(state, event) do
        case handler.(state) do
          {:continue, %State{} = state} ->
            if debug? do
              Logger.debug("Axon.Loop handled event #{inspect(event)} with status :continue")
            end

            {:cont, {:continue, state}}

          {:halt_epoch, %State{} = state} ->
            if debug? do
              Logger.debug("Axon.Loop handled event #{inspect(event)} with status :halt_epoch")
            end

            {:halt, {:halt_epoch, state}}

          {:halt_loop, %State{} = state} ->
            if debug? do
              Logger.debug("Axon.Loop handled event #{inspect(event)} with status :halt_loop")
            end

            {:halt, {:halt_loop, state}}

          invalid ->
            raise ArgumentError,
                  "invalid value #{inspect(invalid)} returned from event handler" <>
                    " triggered on #{inspect(event)}, event handler must return" <>
                    " a tuple of {status, state} where status is one of :halt_epoch," <>
                    " :halt_loop, or :continue and state is an updated State struct"
        end
      else
        if debug? do
          Logger.debug("Axon.Loop no handlers fired for event #{inspect(event)}")
        end

        {:cont, {:continue, state}}
      end
    end)
  end

  defp update_counts(%State{event_counts: event_counts} = state, event)
       when event in [:iteration_started, :iteration_completed] do
    updated_counts =
      Map.update(event_counts, event, %{total: 1, epoch: 1}, fn total_and_epoch ->
        total_and_epoch
        |> Map.update!(:total, &(&1 + 1))
        |> Map.update!(:epoch, &(&1 + 1))
      end)

    %{state | event_counts: updated_counts}
  end

  defp update_counts(%State{event_counts: event_counts} = state, event)
       when event in [:epoch_halted, :epoch_completed] do
    updated_counts =
      event_counts
      |> Map.update(:iteration_started, %{total: 0, epoch: 0}, &%{&1 | epoch: 0})
      |> Map.update(:iteration_completed, %{total: 0, epoch: 0}, &%{&1 | epoch: 0})
      |> Map.update(event, 1, &(&1 + 1))

    %{state | event_counts: updated_counts}
  end

  defp update_counts(%State{event_counts: event_counts} = state, event) do
    %{state | event_counts: Map.update(event_counts, event, 1, fn x -> x + 1 end)}
  end

  # Builds the overall batch step function from the given
  # step function and metrics. We need to run both step and metric
  # functions from within here to ensure they can be JIT compiled
  # if that's desired
  defp build_batch_fn(%Loop{step: step_fn, keep_gradients?: keep?, metrics: metric_fns}) do
    fn data, iter, pstate, metrics ->
      new_step_state =
        if is_boolean(keep?) do
          # Trainer loss is an epoch average. The optimizer step count stays cumulative.
          step_fn.(data, Map.put(pstate, :epoch_iteration, iter))
        else
          step_fn.(data, pstate)
        end

      new_metrics =
        metrics
        |> Enum.zip_with(metric_fns, fn {k, avg}, {k, {v, _}} ->
          # Supervised training already computed the running loss for this batch.
          case new_step_state do
            %{loss: loss} when k == "loss" -> {k, loss}
            _ -> {k, v.(avg, List.wrap(new_step_state), iter)}
          end
        end)
        |> Map.new()

      {new_step_state, new_metrics}
    end
  end

  # The metrics passed to a strict batch function must already have the types
  # it returns, or they stop matching the compiled template on the second
  # batch. Metrics may read anything the step returns, including fields it
  # creates, so the types come from tracing the batch function itself. Only
  # zeros are returned, so neither the step nor the metrics are computed.
  defp infer_metrics(_batch_fn, _data, _iter, _step_state, metrics, _jit_opts)
       when metrics == %{},
       do: metrics

  defp infer_metrics(batch_fn, data, iter, step_state, metrics, jit_opts) do
    infer = fn data, iter, step_state, metrics ->
      {_, new_metrics} = batch_fn.(data, iter, step_state, metrics)
      zeros_like(new_metrics)
    end

    maybe_jit(infer, [data, iter, step_state, metrics], true, jit_opts)
  end

  # Without inferred types, epochs start from the default zeros.
  defp typed_zeros({:compiled, _, _, %{} = zeros}, _default), do: zeros
  defp typed_zeros(_batch_fn, default), do: default

  defp build_objective(objective) when is_function(objective, 4), do: {objective, nil}

  defp build_objective(loss) do
    loss_fn = build_loss_fn(loss)

    objective = fn forward, state, inputs, targets ->
      output = forward.(state, inputs)
      {loss_fn.(targets, output.prediction, inputs), output}
    end

    {objective, loss_fn}
  end

  # Builds a loss function from an atom, function, or list of. Valid loss
  # functions must be one of an atom matching the name of a function in
  # Axon.Losses, an arity-2 function of the form loss(y_true, y_pred), an
  # arity-3 function loss(y_true, y_pred, x) which also gets the batch
  # inputs, or a list of 2-tuples of {loss, weight} for constructing a simple
  # joint, multi-objective loss function. The built function always takes
  # the inputs as its third argument.
  # TODO(seanmor5): Configurable per-batch reductions
  # TODO(seanmor5): Configurable multi-objective reductions
  @doc false
  def build_loss_fn(loss) do
    case loss do
      loss_name when is_atom(loss_name) and loss_name in @valid_axon_losses ->
        fn y_true, y_pred, _x ->
          check_loss_shapes!(loss_name, y_true, y_pred)
          apply(Axon.Losses, loss_name, [y_true, y_pred, [reduction: :mean]])
        end

      loss_fn when is_function(loss, 2) ->
        fn y_true, y_pred, _x -> loss_fn.(y_true, y_pred) end

      loss_fn when is_function(loss, 3) ->
        loss_fn

      [{_, _} | _] = losses ->
        fn y_true, y_pred, x ->
          check_multi_output_shapes!(length(losses), y_true, y_pred)

          {_, loss} =
            Enum.reduce(losses, {0, Nx.tensor(0)}, fn {loss, weight}, {i, acc_loss} ->
              loss_fn = build_loss_fn(loss)

              y_true_i = elem(y_true, i)
              y_pred_i = elem(y_pred, i)

              new_acc_loss =
                y_true_i
                |> loss_fn.(y_pred_i, x)
                |> Nx.multiply(weight)
                |> Nx.add(acc_loss)

              {i + 1, new_acc_loss}
            end)

          loss
        end

      invalid ->
        raise ArgumentError,
              "Invalid loss function #{inspect(invalid)}, a valid loss" <>
                " function is an atom which matches a function in Axon.Losses," <>
                " an arity-2 function of the form loss(y_true, y_pred), an arity-3" <>
                " function of the form loss(y_true, y_pred, x) which also receives the" <>
                " batch inputs, or a list of 2-tuples of {loss, weight} for" <>
                " multi-objective models. Training also accepts an arity-4 objective function"
    end
  end

  # The built-in losses all document y_true and y_pred as having identical
  # shapes and the trainer never passes sparse: true, so anything else would
  # either fail with a raw Nx broadcast error or silently broadcast into a
  # meaningless loss (e.g. integer labels against one-hot predictions). These
  # checks run while the step function is traced, so they must only read
  # shapes and never inspect an expression tensor directly.
  defp check_loss_shapes!(loss_name, %Nx.Tensor{} = y_true, %Nx.Tensor{} = y_pred) do
    true_shape = Nx.shape(y_true)
    pred_shape = Nx.shape(y_pred)

    if true_shape != pred_shape do
      raise ArgumentError,
            "the targets given to Axon.Losses.#{loss_name}/3 have shape #{inspect(true_shape)}" <>
              " but the model prediction has shape #{inspect(pred_shape)}," <>
              " Axon.Losses.#{loss_name}/3 expects targets and predictions of the same shape. " <>
              loss_shape_hint(loss_name, true_shape, pred_shape)
    end
  end

  defp check_loss_shapes!(loss_name, y_true, y_pred) do
    raise ArgumentError,
          "expected the targets and the model prediction to be tensors when training with" <>
            " the built-in loss #{inspect(loss_name)}, got targets:" <>
            " #{inspect(Nx.to_template(y_true))} and prediction:" <>
            " #{inspect(Nx.to_template(y_pred))}. For models with container outputs pass" <>
            " a list of {loss, weight} tuples, one per output, or a custom loss function" <>
            " to Axon.Loop.trainer/4"
  end

  defp loss_shape_hint(loss_name, true_shape, pred_shape) do
    cond do
      tuple_size(true_shape) > 0 and tuple_size(pred_shape) > 0 and
          elem(true_shape, 0) != elem(pred_shape, 0) ->
        "The batch axes differ (#{elem(true_shape, 0)} vs #{elem(pred_shape, 0)}), which" <>
          " usually means the inputs and targets in your dataset are not batched together;" <>
          " make sure every {input, target} pair given to Axon.Loop.run/4 comes from the" <>
          " same batch"

      loss_name == :categorical_cross_entropy and
          (tuple_size(true_shape) < tuple_size(pred_shape) or
             elem(true_shape, tuple_size(true_shape) - 1) == 1) ->
        "If your targets are integer class labels, either one-hot encode them, e.g." <>
          " Nx.equal(Nx.reshape(labels, {:auto, 1}), Nx.iota({1, num_classes})), or use" <>
          " sparse targets through a custom loss:" <>
          " &Axon.Losses.categorical_cross_entropy(&1, &2, sparse: true, reduction: :mean)"

      true ->
        "Check that the output size of the last layer of your model matches your targets"
    end
  end

  defp check_multi_output_shapes!(n, y_true, y_pred) do
    unless is_tuple(y_true) and tuple_size(y_true) == n and
             is_tuple(y_pred) and tuple_size(y_pred) == n do
      raise ArgumentError,
            "a list of #{n} weighted losses expects the model prediction and the targets to" <>
              " be tuples with #{n} elements, one per output, got targets:" <>
              " #{inspect(Nx.to_template(y_true))} and prediction:" <>
              " #{inspect(Nx.to_template(y_pred))}"
    end
  end

  # The training step keeps a running average of the loss against a scalar
  # accumulator, so a non-scalar loss changes the step state template and only
  # fails on the next batch with an unrelated-looking Nx compile error.
  defp check_loss_output!(%Nx.Tensor{} = loss) do
    if Nx.shape(loss) != {} do
      raise ArgumentError, non_scalar_loss_message(Nx.to_template(loss))
    end
  end

  defp check_loss_output!(loss) when is_number(loss), do: :ok

  defp check_loss_output!(loss), do: raise(ArgumentError, non_scalar_loss_message(loss))

  defp non_scalar_loss_message(got) do
    "expected the loss function to return a scalar tensor, got #{inspect(got)}." <>
      " The training step accumulates a single loss value per batch, so custom loss" <>
      " functions must reduce the per-example loss to a scalar, for example with Nx.mean/1," <>
      " and functions from Axon.Losses must be called with reduction: :mean or reduction: :sum"
  end

  # Builds model init and forward functions from an Axon struct,
  # a tuple of Axon structs, or a tuple of init / forward
  # functions. Model functions are essentially just model
  # init / apply functions.
  defp build_model_fns(%Axon{} = model, mode, opts) do
    Axon.build(model, [mode: mode] ++ opts)
  end

  defp build_model_fns({init_fn, forward_fn}, _, _opts)
       when is_function(init_fn, 2) and is_function(forward_fn, 2) do
    {init_fn, forward_fn}
  end

  defp build_model_fns(invalid, _, _) do
    raise ArgumentError,
          "Invalid model #{inspect(invalid)}, a valid model" <>
            " is an Axon struct or a tuple of {init_fn, forward_fn} with signatures" <>
            " init_fn() :: model_state, forward_fn(model_state, inp) :: prediction"
  end

  # Builds optimizer init and update functions either from an atom
  # or a tuple of init / update functions. The init and update functions
  # match the signatures of those defined in Polaris.Updates. If the
  # optimizer is an atom, it must match the name of a function in
  # Polaris.Optimizers.
  defp build_optimizer_fns(optimizer)
       when is_atom(optimizer) and optimizer in @valid_polaris_optimizers do
    apply(Polaris.Optimizers, optimizer, [])
  end

  defp build_optimizer_fns({init_optimizer_fn, update_optimizer_fn})
       when is_function(init_optimizer_fn, 1) and is_function(update_optimizer_fn, 3) do
    {init_optimizer_fn, update_optimizer_fn}
  end

  defp build_optimizer_fns(invalid) do
    raise ArgumentError,
          "Invalid optimizer #{inspect(invalid)}, a valid optimizer" <>
            " is an atom matching the name of an optimizer in Polaris.Optimizers" <>
            " or a tuple of {init_fn, update_fn}. See Polaris.Updates for more" <>
            " information on building optimizers using the low-level API"
  end

  # Builds loss scale init, scale, and unscale functions either from an
  # atom or a tuple of init, scale, unscale functions. The init, scale, and
  # unscale functions match the signatures of those defined in Axon.LossScale.
  # If the loss scale is an atom, it must match the name of a function in
  # Axon.LossScale
  defp build_loss_scale_fns(loss_scale)
       when is_atom(loss_scale) and loss_scale in @valid_axon_loss_scale do
    apply(Axon.LossScale, loss_scale, [])
  end

  defp build_loss_scale_fns({init_scale_fn, scale_fn, unscale_fn})
       when is_function(init_scale_fn, 0) and is_function(scale_fn, 2) and
              is_function(unscale_fn, 2) do
    {init_scale_fn, scale_fn, unscale_fn}
  end

  defp build_loss_scale_fns(invalid) do
    raise ArgumentError,
          "Invalid loss scale #{inspect(invalid)}, a valid" <>
            " loss scale is an atom matching the name of a loss" <>
            " scale implementation in Axon.LossScale or a 3-tuple" <>
            " of {init_scale, scale_fn, unscale_fn}. See Axon.LossScale" <>
            " for more information"
  end

  # Builds a metric function from an atom or function and a transform.
  # A valid metric is an atom which matches the name of a function in
  # Axon.Metrics or a function which takes an arbitrary number of parameters
  # and returns an output of arbitrary shape/type. Transforms are field(s)
  # to extract from the step state, or a function which transforms the step
  # state before it is passed to the metric function.
  # TODO(seanmor5): Reconsider the form of the metric transform
  defp build_metric_fn(metric, accumulator, transform_or_fields) do
    transform_fn =
      case transform_or_fields do
        [_ | _] = fields ->
          fn output ->
            fields
            |> Enum.reduce([], fn field, acc -> [output[field] | acc] end)
            |> Enum.reverse()
          end

        field when is_atom(field) ->
          fn output ->
            output[field]
          end

        transform when is_function(transform, 1) ->
          transform

        invalid ->
          raise ArgumentError,
                "Invalid metric transform #{inspect(invalid)}, a valid" <>
                  " transform is an atom or list of atoms specifying field(s)" <>
                  " to extract from the step state, or an arity-1 function" <>
                  " applied to the step state"
      end

    metric_fn =
      case metric do
        metric when is_atom(metric) ->
          fn output ->
            output
            |> transform_fn.()
            |> then(&apply(Axon.Metrics, metric, &1))
          end

        metric_fn when is_function(metric) ->
          fn output ->
            output
            |> transform_fn.()
            |> then(&apply(metric_fn, &1))

            # |> List.wrap()
          end

        invalid ->
          raise ArgumentError,
                "Invalid metric #{inspect(invalid)}, a valid metric" <>
                  " is an atom which matches the name of a function in" <>
                  " Axon.Metrics or a function which takes a transformed" <>
                  " step state and returns a value"
      end

    case accumulator do
      acc_fun when acc_fun in [:running_average, :running_sum] ->
        apply(Axon.Metrics, acc_fun, [metric_fn])

      acc_fun when is_function(acc_fun, 3) ->
        &acc_fun.(&1, apply(metric_fn, &2), &3)

      invalid ->
        raise ArgumentError,
              "Invalid accumulation function #{inspect(invalid)}, a valid" <>
                " accumulation function is an atom which matches the name" <>
                " of an accumulation function in Axon.Metrics, or an arity-3" <>
                " function which takes current accumulator, observation, and" <>
                " iteration and returns an updated accumulator"
    end
  end

  # Builds a filter function from an atom, keyword list, or function. A
  # valid filter is an atom which matches on of the valid predicates `:always`
  # or `:once`, a keyword which matches one of the valid predicate-value pairs
  # such as `every: N`, or a function which takes loop state and the current event
  # and returns `true` to run the handler of `false` to avoid it.
  defp build_filter_fn(filter) do
    case filter do
      :always ->
        fn _, _ -> true end

      :first ->
        fn %State{event_counts: counts}, event ->
          case counts[event] do
            1 -> true
            %{total: 1} -> true
            _ -> false
          end
        end

      filters when is_list(filters) ->
        Enum.reduce(filters, fn _, _ -> true end, fn
          {:every, {key, n}}, acc ->
            fn state, event ->
              acc.(state, event) and filter_every_n(state, event, key, n)
            end

          {:every, n}, acc ->
            fn state, event ->
              acc.(state, event) and filter_every_n(state, event, :total, n)
            end

          {:before, {key, n}}, acc ->
            fn state, event ->
              acc.(state, event) and filter_before_n(state, event, key, n)
            end

          {:before, n}, acc ->
            fn state, event ->
              acc.(state, event) and filter_before_n(state, event, :total, n)
            end

          {:after, {key, n}}, acc ->
            fn state, event ->
              acc.(state, event) and filter_after_n(state, event, key, n)
            end

          {:after, n}, acc ->
            fn state, event ->
              acc.(state, event) and filter_after_n(state, event, :total, n)
            end

          {:once, {key, n}}, acc ->
            fn state, event ->
              acc.(state, event) and filter_once_n(state, event, key, n)
            end

          {:once, n}, acc ->
            fn state, event ->
              acc.(state, event) and filter_once_n(state, event, :total, n)
            end
        end)

      fun when is_function(fun, 2) ->
        fun

      invalid ->
        raise ArgumentError,
              "Invalid filter #{inspect(invalid)}, a valid filter" <>
                " is an atom which matches a valid filter predicate" <>
                " such as :always or :once, a keyword of predicate-value" <>
                " pairs such as every: N, or an arity-2 function which takes" <>
                " loop state and current event and returns true or false"
    end
  end

  defp filter_every_n(%State{event_counts: counts}, event, key, n) do
    count = get_count(counts, event, key)
    rem(count - 1, n) == 0
  end

  defp filter_after_n(%State{event_counts: counts}, event, key, n) do
    count = get_count(counts, event, key)
    count > n
  end

  defp filter_before_n(%State{event_counts: counts}, event, key, n) do
    count = get_count(counts, event, key)
    count < n
  end

  defp filter_once_n(%State{event_counts: counts}, event, key, n) do
    count = get_count(counts, event, key)
    count == n
  end

  defp get_count(counts, event, key) do
    case counts[event] do
      %{^key => count} -> count
      count -> count
    end
  end

  # JIT-compiles the given function if jit_compile? is true
  # otherwise just applies the function with the given arguments
  defp maybe_jit(fun, args, jit_compile?, jit_opts) do
    if jit_compile? do
      # If there is a disk cache, we only want it to apply to the batch function
      jit_opts =
        if is_binary(jit_opts[:cache]), do: Keyword.delete(jit_opts, :cache), else: jit_opts

      apply(Nx.Defn.jit(fun, jit_opts), args)
    else
      apply(fun, args)
    end
  end

  defp us_to_ms(time), do: Float.round(time / 1000, 1)
end

defmodule Axon.Loop.FusedTest do
  use Axon.Case, async: true

  alias Axon.Loop
  alias Axon.Loop.State

  setup do
    model = Axon.input("input", shape: {nil, 4}) |> Axon.dense(2)

    data =
      for i <- 1..10 do
        x = Nx.iota({2, 4}, type: :f32) |> Nx.add(i)
        {x, Nx.multiply(Nx.iota({2, 2}, type: :f32), i)}
      end

    %{model: model, data: data}
  end

  defp trainer(model) do
    Loop.trainer(model, :mean_squared_error, :sgd, log: 0, seed: 0)
  end

  defp run(loop, data, opts) do
    Loop.run(loop, data, Axon.ModelState.empty(), opts ++ [compiler: test_compiler()])
  end

  # Runs the loop with and without fusion, returning both final states
  defp run_both(loop, data, opts \\ []) do
    {fuse, opts} = Keyword.pop(opts, :fuse, true)
    opts = Keyword.put_new(opts, :epochs, 2)

    {run(loop, data, opts), run(loop, data, [fuse: fuse] ++ opts)}
  end

  describe "equivalence with the unfused loop" do
    test "trains to the same parameters and metrics", %{model: model, data: data} do
      loop = model |> trainer() |> Loop.metric(:mean_absolute_error, "mae")

      {unfused, fused} = run_both(loop, data)

      assert assert_all_close(unfused.step_state[:model_state], fused.step_state[:model_state])
      assert assert_all_close(unfused.metrics, fused.metrics)
      assert unfused.epoch == fused.epoch
      assert unfused.iteration == fused.iteration
      assert unfused.status == fused.status
      assert unfused.event_counts == fused.event_counts
    end

    test "matches when the loop is bounded by :iterations", %{model: model, data: data} do
      loop = model |> trainer() |> Loop.metric(:mean_absolute_error, "mae")

      {unfused, fused} = run_both(loop, data, iterations: 4)

      assert assert_all_close(unfused.step_state[:model_state], fused.step_state[:model_state])
      assert assert_all_close(unfused.metrics, fused.metrics)
      assert unfused.event_counts == fused.event_counts
      assert fused.event_counts[:iteration_completed][:total] == 8
    end

    test "matches when the chunk size does not divide the data", %{model: model, data: data} do
      loop = model |> trainer() |> Loop.metric(:mean_absolute_error, "mae")

      # 10 batches in chunks of 3, so the last chunk of each epoch is padded
      {unfused, fused} = run_both(loop, data, fuse: 3)

      assert assert_all_close(unfused.step_state[:model_state], fused.step_state[:model_state])
      assert assert_all_close(unfused.metrics, fused.metrics)
      assert unfused.event_counts == fused.event_counts
    end

    test "matches for an evaluation loop", %{model: model, data: data} do
      %{step_state: %{model_state: model_state}} =
        model |> trainer() |> run(data, epochs: 1)

      loop = model |> Loop.evaluator() |> Loop.metric(:mean_absolute_error, "mae")

      {unfused, fused} =
        ExUnit.CaptureIO.capture_io(fn ->
          unfused = Loop.run(loop, data, model_state, compiler: test_compiler())
          fused = Loop.run(loop, data, model_state, compiler: test_compiler(), fuse: true)
          send(self(), {unfused, fused})
        end)
        |> then(fn _ -> receive do: (both -> both) end)

      assert assert_all_close(unfused.metrics, fused.metrics)
      assert assert_all_close(unfused.step_state, fused.step_state)
    end

    test "matches for a loop with no metrics", %{data: data} do
      loop =
        Loop.loop(
          fn {x, _}, state -> %{state | total: Nx.add(state.total, Nx.sum(x))} end,
          fn _, _ -> %{total: Nx.tensor(0.0)} end
        )

      {unfused, fused} = run_both(loop, data)

      assert assert_all_close(unfused.step_state, fused.step_state)
    end
  end

  describe "data" do
    test "stops at data exhaustion when :iterations is not set", %{model: model, data: data} do
      %State{} =
        state =
        model
        |> trainer()
        |> run(data, epochs: 1, fuse: true)

      assert state.event_counts[:iteration_completed][:total] == length(data)
    end

    test "pulls exactly as many batches as it steps", %{model: model} do
      {:ok, counter} = Agent.start_link(fn -> 0 end)

      data =
        Stream.repeatedly(fn ->
          Agent.update(counter, &(&1 + 1))
          {Nx.iota({2, 4}, type: :f32), Nx.iota({2, 2}, type: :f32)}
        end)

      model
      |> trainer()
      |> run(data, epochs: 2, iterations: 3, fuse: true)

      # One batch is taken up front by Axon.Loop.run to infer shapes
      assert Agent.get(counter, & &1) == 1 + 2 * 3
    end
  end

  describe "events" do
    test "fires epoch level events with a full loop state", %{model: model, data: data} do
      pid = self()

      handler = fn event ->
        fn state ->
          send(pid, {event, state.epoch, state.step_state[:model_state]})
          {:continue, state}
        end
      end

      model
      |> trainer()
      |> Loop.handle_event(:epoch_started, handler.(:epoch_started))
      |> Loop.handle_event(:epoch_completed, handler.(:epoch_completed))
      |> run(data, epochs: 2, fuse: true)

      for epoch <- 0..1, event <- [:epoch_started, :epoch_completed] do
        assert_received {^event, ^epoch, %Axon.ModelState{}}
      end
    end

    test "fires iteration events once per iteration", %{model: model, data: data} do
      pid = self()

      model
      |> trainer()
      |> Loop.handle_event(:iteration_started, fn state ->
        send(pid, {:iteration_started, state.iteration})
        {:continue, state}
      end)
      |> Loop.handle_event(:iteration_completed, fn state ->
        send(pid, {:iteration_completed, state.iteration, state.metrics})
        {:continue, state}
      end)
      |> run(data, epochs: 1, fuse: true)

      for i <- 0..9 do
        assert_received {:iteration_started, ^i}
        assert_received {:iteration_completed, ^i, %{"loss" => _}}
      end

      refute_received {:iteration_started, _}
      refute_received {:iteration_completed, _, _}
    end

    test "gives custom iteration handlers the current step state", %{model: model, data: data} do
      pid = self()

      model
      |> trainer()
      |> Loop.handle_event(:iteration_completed, fn state ->
        send(pid, {:step_state, state.step_state})
        {:continue, state}
      end)
      |> run(data, epochs: 1, iterations: 1, fuse: true)

      assert_received {:step_state, %{model_state: %Axon.ModelState{}}}
    end

    test "counts iteration events the same as the unfused loop", %{model: model, data: data} do
      loop =
        model
        |> trainer()
        |> Loop.handle_event(:iteration_completed, &{:continue, &1})

      {unfused, fused} = run_both(loop, data)

      assert unfused.event_counts == fused.event_counts
    end

    test "keeps metrics and handler metadata returned by iteration handlers", %{
      model: model,
      data: data
    } do
      state =
        model
        |> trainer()
        |> Loop.handle_event(:iteration_completed, fn state ->
          metrics = Map.put(state.metrics, "loss", Nx.tensor(1.0))
          metadata = Map.update(state.handler_metadata, :seen, 1, &(&1 + 1))
          {:continue, %{state | metrics: metrics, handler_metadata: metadata}}
        end)
        |> run(data, epochs: 1, fuse: true)

      assert state.handler_metadata[:seen] == 10
      assert_equal(state.metrics[0]["loss"], Nx.tensor(1.0))
    end
  end

  describe "halting" do
    test "halts the epoch from an iteration handler", %{model: model, data: data} do
      loop =
        model
        |> trainer()
        |> Loop.handle_event(:iteration_completed, fn state ->
          if state.iteration == 2 do
            {:halt_epoch, state}
          else
            {:continue, state}
          end
        end)

      {unfused, fused} = run_both(loop, data)

      assert fused.event_counts == unfused.event_counts
      assert fused.event_counts[:epoch_halted] == 2
    end

    test "custom iteration handlers halt at the exact batch for any chunk size", %{
      model: model,
      data: data
    } do
      loop =
        model
        |> trainer()
        |> Loop.handle_event(:iteration_completed, fn state ->
          if state.iteration == 2 do
            {:halt_epoch, state}
          else
            {:continue, state}
          end
        end)

      {unfused, fused} = run_both(loop, data, fuse: 1)

      # A chunk of one batch halts exactly where the unfused loop does
      assert fused.event_counts == unfused.event_counts
      assert_all_close(fused.step_state[:model_state], unfused.step_state[:model_state])

      # A larger requested chunk must not allow extra training steps.
      {_, chunked} = run_both(loop, data, fuse: 32)
      assert chunked.event_counts == unfused.event_counts
      assert assert_all_close(chunked.step_state[:model_state], unfused.step_state[:model_state])
    end

    test "halts the loop from an iteration handler", %{model: model, data: data} do
      loop =
        model
        |> trainer()
        |> Loop.handle_event(:iteration_completed, fn state ->
          if state.iteration == 1 do
            {:halt_loop, state}
          else
            {:continue, state}
          end
        end)

      {unfused, fused} = run_both(loop, data, epochs: 5)

      assert fused.status == :halted
      assert fused.epoch == 0
      assert fused.event_counts[:iteration_completed][:total] == 2
      assert fused.event_counts == unfused.event_counts
    end

    test "halts from an epoch handler", %{model: model, data: data} do
      loop =
        model
        |> trainer()
        |> Loop.handle_event(:epoch_completed, fn state ->
          if state.epoch == 0 do
            {:halt_loop, state}
          else
            {:continue, state}
          end
        end)

      {unfused, fused} = run_both(loop, data, epochs: 5)

      assert fused.status == :halted
      assert fused.epoch == 0
      assert fused.event_counts == unfused.event_counts
    end
  end

  describe "fusion regressions" do
    defp sum_loop do
      Loop.loop(
        fn x, s -> %{s | total: Nx.add(s.total, x)} end,
        fn sample, _ ->
          %{total: Nx.broadcast(Nx.tensor(0, type: Nx.type(sample)), Nx.shape(sample))}
        end
      )
    end

    test "halting at iteration_started prevents that step" do
      loop = Loop.handle_event(sum_loop(), :iteration_started, &{:halt_loop, &1})

      for size <- [1, 3] do
        state = run(loop, [Nx.tensor(1.0), Nx.tensor(2.0)], fuse: size)
        assert state.status == :halted
        assert_equal(state.step_state.total, Nx.tensor(0.0))
        assert state.event_counts.iteration_completed.total == 0
      end
    end

    test "a one-time metric edit affects the next accumulated value" do
      loop =
        sum_loop()
        |> Loop.metric(&Function.identity/1, "sum", :running_sum, [:total])
        |> Loop.handle_event(
          :iteration_completed,
          fn state ->
            {:continue, put_in(state.metrics["sum"], Nx.tensor(100.0))}
          end,
          :first
        )

      result = run(loop, [Nx.tensor(1.0), Nx.tensor(2.0)], fuse: 2)
      assert_equal(result.metrics[0]["sum"], Nx.tensor(103.0))
    end

    test "infers vector and double precision metrics before compiling the while loop" do
      loop = Loop.metric(sum_loop(), &Function.identity/1, "sum", :running_sum, [:total])

      for x <- [Nx.tensor([1.0, 2.0]), Nx.tensor(1.0, type: :f64)] do
        {expected, result} = run_both(loop, [x, x, x], fuse: 2)
        assert Nx.type(result.metrics[0]["sum"]) == Nx.type(x)
        assert Nx.shape(result.metrics[0]["sum"]) == Nx.shape(x)
        assert_equal(expected.metrics, result.metrics)
      end
    end

    test "a checkpoint at the iteration limit does not perform an extra update" do
      batch = Nx.tensor(1.0)
      loop = sum_loop()
      checkpoint = run(loop, [batch], iterations: 1)
      checkpoint = %{checkpoint | iteration: 1}

      for fuse <- [false, 2] do
        resumed = run(Loop.from_state(loop, checkpoint), [batch], fuse: fuse)
        assert_equal(resumed.step_state.total, batch)
      end
    end

    test "built-in progress logs use the right metric for each real batch", %{
      model: model,
      data: data
    } do
      loop = Loop.trainer(model, :mean_squared_error, :sgd, log: 2, seed: 0)

      log = fn fuse ->
        ExUnit.CaptureIO.capture_io(fn ->
          run(loop, Enum.take(data, 5), fuse: fuse)
        end)
      end

      assert log.(3) == log.(false)
    end

    test "non-strict chunks can recompile at a shape boundary" do
      loop = Loop.loop(fn x, s -> Nx.add(s, Nx.sum(x)) end, fn _, _ -> Nx.tensor(0.0) end)
      data = [Nx.tensor([1.0]), Nx.tensor([2.0]), Nx.tensor([3.0, 4.0])]
      result = run(loop, data, fuse: 2, strict?: false)
      assert_equal(result.step_state, Nx.tensor(10.0))
    end

    test "strict fusion checks batches across chunk boundaries" do
      assert_raise ArgumentError, ~r/batch 2 of epoch 0/, fn ->
        run(sum_loop(), [Nx.tensor(1.0), Nx.tensor(2.0), Nx.tensor(3)], fuse: 2)
      end
    end

    test "retains the final gradient and clears donation flags", %{model: model, data: data} do
      loop =
        Loop.trainer(model, :mean_squared_error, :sgd, seed: 0, log: 0, keep_gradients?: true)

      reference = run(loop, data, [])
      result = run(loop, data, fuse: 3, donate_state?: true)

      assert assert_all_close(reference.step_state.gradients, result.step_state.gradients,
               atol: 1.0e-4
             )

      assert assert_all_close(reference.step_state.model_state, result.step_state.model_state,
               atol: 1.0e-4
             )

      refute Enum.any?(Nx.Defn.Composite.flatten_list([result.step_state]), &Nx.donatable?/1)
    end
  end

  describe "validation" do
    test "raises when jit compilation is disabled", %{model: model, data: data} do
      assert_raise ArgumentError, ~r/cannot fuse a loop with jit_compile\?: false/, fn ->
        model |> trainer() |> run(data, epochs: 1, fuse: true, jit_compile?: false)
      end
    end

    test "raises on an invalid chunk size", %{model: model, data: data} do
      assert_raise ArgumentError, ~r/invalid value 0 for :fuse/, fn ->
        model |> trainer() |> run(data, epochs: 1, fuse: 0)
      end
    end
  end
end

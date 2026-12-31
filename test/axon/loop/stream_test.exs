defmodule Axon.Loop.StreamTest do
  use Axon.Case, async: true

  alias Axon.Loop
  alias Axon.Loop.State

  @data [Nx.tensor(1.0), Nx.tensor(2.0)]

  # "sum" adds up the batches of one epoch and :seen counts every step
  defp counting_loop do
    fn batch, state -> %{last: batch, seen: Nx.add(state.seen, 1)} end
    |> Loop.loop(fn _, _ -> %{last: Nx.tensor(0.0), seen: Nx.tensor(0)} end)
    |> Loop.metric(&Nx.sum/1, "sum", :running_sum, [:last])
  end

  defp stream(loop, opts) do
    Loop.stream(loop, @data, %{}, [compiler: test_compiler()] ++ opts)
  end

  defp run(loop, opts) do
    Loop.run(loop, @data, %{}, [compiler: test_compiler()] ++ opts)
  end

  defp assert_fresh_epoch(%State{} = state, epoch) do
    assert state.epoch == epoch
    assert state.iteration == length(@data)
    assert_equal(state.metrics["sum"], Nx.tensor(3.0))
  end

  describe "options" do
    test "rejects epochs which are not a non-negative integer or :infinity" do
      for epochs <- [1.0, 2.5, -1] do
        assert_raise ArgumentError, ~r/epochs/, fn ->
          # Bounded, so that accepting the value cannot hang the test
          counting_loop() |> stream(epochs: epochs) |> Enum.take(3)
        end
      end
    end

    test "rejects donate_state?: true" do
      assert_raise ArgumentError, ~r/donate_state\?/, fn ->
        counting_loop() |> stream(epochs: 1, donate_state?: true) |> Enum.take(1)
      end
    end

    test "supports :fuse" do
      for fuse <- [true, 1, 2, 3] do
        assert [first, second] =
                 counting_loop() |> stream(epochs: 2, fuse: fuse) |> Enum.take(3)

        assert_fresh_epoch(first, 0)
        assert_fresh_epoch(second, 1)
        assert_equal(second.step_state.seen, Nx.tensor(4))
      end
    end
  end

  describe "halted epochs" do
    test "a skipped epoch is not emitted and does not leak into the next one" do
      loop =
        Loop.handle_event(counting_loop(), :epoch_started, fn state ->
          if state.event_counts.epoch_started == 1 do
            {:halt_epoch, state}
          else
            {:continue, state}
          end
        end)

      assert [first, second] = loop |> stream(epochs: 3) |> Enum.take(4)
      assert_fresh_epoch(first, 1)
      assert_fresh_epoch(second, 2)

      metrics = run(loop, epochs: 3).metrics
      assert_equal(metrics[1]["sum"], Nx.tensor(3.0))
      assert_equal(metrics[2]["sum"], Nx.tensor(3.0))
    end

    test "a partially run epoch resets the iteration and metrics" do
      loop =
        Loop.handle_event(counting_loop(), :iteration_completed, fn state ->
          if state.event_counts.iteration_completed.total == 1 do
            {:halt_epoch, state}
          else
            {:continue, state}
          end
        end)

      assert [first, second] = loop |> stream(epochs: 3) |> Enum.take(4)
      assert_fresh_epoch(first, 1)
      assert_fresh_epoch(second, 2)
      assert_equal(second.step_state.seen, Nx.tensor(5))
    end

    test "halting mid-epoch ends the stream without a partial snapshot" do
      loop = Loop.handle_event(counting_loop(), :iteration_completed, &{:halt_loop, &1})
      assert [] == loop |> stream(epochs: :infinity) |> Enum.take(1)
      assert %State{status: :halted, step_state: %{seen: seen}} = run(loop, epochs: :infinity)
      assert_equal(seen, Nx.tensor(1))
    end

    test "halting the loop when an epoch completes still emits that epoch" do
      loop = Loop.handle_event(counting_loop(), :epoch_completed, &{:halt_loop, &1})

      assert [state] = loop |> stream(epochs: 3) |> Enum.take(4)
      assert state.status == :halted
      assert_fresh_epoch(state, 0)

      final = run(loop, epochs: 3)
      assert_equal(final.step_state.seen, Nx.tensor(2))
      assert_equal(final.metrics[0]["sum"], Nx.tensor(3.0))
      assert_equal(final.metrics[1]["sum"], Nx.tensor(0.0))
    end
  end

  describe "from_state/2" do
    test "resumes a streamed epoch from the next one" do
      [first] = counting_loop() |> stream(epochs: 1) |> Enum.take(2)
      restored = first |> Loop.serialize_state() |> Loop.deserialize_state()
      resumed = Loop.from_state(counting_loop(), restored)

      assert [second] = resumed |> stream(epochs: 1) |> Enum.take(2)
      assert_fresh_epoch(second, 1)
      assert_equal(second.step_state.seen, Nx.tensor(4))

      final = run(resumed, epochs: 1)
      assert Map.keys(final.metrics) == [0, 1]
      assert_equal(final.metrics[0]["sum"], Nx.tensor(3.0))
      assert_equal(final.metrics[1]["sum"], Nx.tensor(3.0))
    end
  end

  describe "trainer" do
    test "reports the loss of each epoch alone while the step count accumulates" do
      model =
        Axon.input("x", shape: {nil, 1}) |> Axon.dense(1, kernel_initializer: :zeros)

      objective = fn forward_fn, model_state, inputs, targets ->
        %{prediction: prediction} = output = forward_fn.(model_state, inputs)
        {Axon.Losses.mean_squared_error(targets, prediction, reduction: :mean), output}
      end

      # The target is read when a batch is pulled, so it can differ per epoch.
      # The model predicts zero and never learns, so the loss is the target squared.
      data =
        Stream.map(1..2, fn _ ->
          {Nx.tensor([[1.0]]), Nx.tensor([[Process.get(:target)]])}
        end)

      for loss <- [:mean_squared_error, objective] do
        Process.put(:target, 10.0)

        states =
          model
          |> Loop.trainer(loss, Polaris.Optimizers.sgd(learning_rate: 0.0), log: 0, seed: 0)
          |> Loop.stream(data, Axon.ModelState.empty(), epochs: 2, compiler: test_compiler())
          |> Enum.map(fn state ->
            Process.put(:target, 20.0)
            state
          end)

        assert [first, second] = states
        assert_all_close(first.metrics["loss"], Nx.tensor(100.0))
        assert_all_close(second.metrics["loss"], Nx.tensor(400.0))
        assert_equal(first.step_state.i, Nx.u64(2))
        assert_equal(second.step_state.i, Nx.u64(4))
      end
    end
  end
end

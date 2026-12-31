defmodule Axon.Loop.FusedBatchesTest do
  use Axon.Case, async: true

  alias Axon.Loop
  alias Axon.Loop.FusedBatches

  @chunk 3
  @mismatch ~r/cannot fuse a loop over batches of different shapes or types/

  defp sum_loop(get \\ & &1) do
    Loop.loop(
      fn batch, state -> %{state | total: Nx.add(state.total, Nx.sum(get.(batch)))} end,
      fn _, _ -> %{total: Nx.tensor(0.0)} end
    )
  end

  defp run(loop, data, opts \\ []) do
    Loop.run(loop, data, %{}, [fuse: @chunk, compiler: test_compiler()] ++ opts)
  end

  defp total(state), do: Nx.to_number(state.step_state.total)

  # Sends a message every time the resource is opened or closed
  defp tracked_stream(batches) do
    test = self()

    Stream.resource(
      fn ->
        send(test, :open)
        batches
      end,
      fn
        [batch | rest] -> {[batch], rest}
        [] -> {:halt, []}
      end,
      fn _ -> send(test, :close) end
    )
  end

  # The loop reads a sample batch before it runs, which opens the resource too
  defp assert_all_closed do
    {:messages, messages} = Process.info(self(), :messages)
    opened = Enum.count(messages, &(&1 == :open))

    assert opened > 0
    assert Enum.count(messages, &(&1 == :close)) == opened
  end

  describe "reduce_while/4" do
    test "yields chunks of at most the chunk size, keeping the last element of a take" do
      for {count, sizes} <- [{1, [1]}, {3, [3]}, {4, [3, 1]}] do
        data = Stream.take(Stream.iterate(1, &(&1 + 1)), count)

        chunks =
          FusedBatches.reduce_while(data, @chunk, [], fn chunk, acc ->
            {:cont, acc ++ [chunk]}
          end)

        assert Enum.map(chunks, &length/1) == sizes
        assert List.flatten(chunks) == Enum.to_list(1..count)
      end
    end

    test "closes the resource on an early halt without reading past the chunk" do
      test = self()

      data =
        Stream.each(tracked_stream(Enum.to_list(1..10)), &send(test, {:read, &1}))

      assert FusedBatches.reduce_while(data, @chunk, nil, fn chunk, _ -> {:halt, chunk} end) ==
               [1, 2, 3]

      assert_received {:read, 3}
      refute_received {:read, 4}
      assert_all_closed()
    end
  end

  describe "stack/2" do
    test "stacks containers and pads with the last batch" do
      batches = [
        %{x: Nx.tensor([1, 2]), y: {Nx.tensor(1.0)}},
        %{x: Nx.tensor([3, 4]), y: {Nx.tensor(2.0)}}
      ]

      %{x: x, y: {y}} = FusedBatches.stack(batches, @chunk)

      assert_equal(x, Nx.tensor([[1, 2], [3, 4], [3, 4]]))
      assert_equal(y, Nx.tensor([1.0, 2.0, 2.0]))
    end

    test "raises on batches which differ in structure, type, shape or names" do
      first = %{x: Nx.tensor([1.0], names: [:a])}

      for other <- [
            %{y: Nx.tensor([1.0], names: [:a])},
            %{x: Nx.tensor([1.0], names: [:a]), y: Nx.tensor(1.0)},
            {Nx.tensor([1.0], names: [:a])},
            %{x: Nx.tensor([1], names: [:a])},
            %{x: Nx.tensor([1.0, 2.0], names: [:a])},
            %{x: Nx.tensor([1.0], names: [:b])}
          ] do
        assert_raise ArgumentError, @mismatch, fn ->
          FusedBatches.stack([first, other], @chunk)
        end
      end
    end
  end

  describe "Loop.run/4 with :fuse" do
    test "steps through every element of a Stream.take/2" do
      for count <- [1, @chunk, @chunk + 1] do
        data = Stream.take(Stream.repeatedly(fn -> Nx.tensor(1.0) end), count)

        assert total(run(sum_loop(), data)) == count
      end
    end

    test "raises on maps with changed or extra keys" do
      loop = sum_loop(& &1.x)

      for other <- [%{y: Nx.tensor(2.0)}, %{a: Nx.tensor(99.0), x: Nx.tensor(2.0)}] do
        assert_raise ArgumentError, @mismatch, fn ->
          run(loop, [%{x: Nx.tensor(1.0)}, other])
        end
      end
    end

    test "raises instead of promoting batches of different types" do
      assert_raise ArgumentError, @mismatch, fn ->
        run(sum_loop(), [Nx.tensor(16_777_217), Nx.tensor(-16_777_216.0)])
      end
    end

    test "closes the resource when a batch does not match" do
      data =
        tracked_stream([Nx.tensor(1.0), Nx.tensor([1.0, 2.0]), Nx.tensor(1.0), Nx.tensor(1.0)])

      assert_raise ArgumentError, @mismatch, fn -> run(sum_loop(), data) end
      assert_all_closed()
    end

    test "closes the resource when an iteration handler raises" do
      loop =
        Loop.handle_event(sum_loop(), :iteration_completed, fn _ -> raise "handler failed" end)

      data = tracked_stream(List.duplicate(Nx.tensor(1.0), 10))

      assert_raise RuntimeError, "handler failed", fn -> run(loop, data) end
      assert_all_closed()
    end

    test "closes the resource when the loop halts early" do
      loop = Loop.handle_event(sum_loop(), :iteration_completed, &{:halt_loop, &1})
      data = tracked_stream(List.duplicate(Nx.tensor(1.0), 10))

      run(loop, data)

      assert_all_closed()
    end

    test "closes the resource when :iterations is reached" do
      data = tracked_stream(List.duplicate(Nx.tensor(1.0), 10))

      assert total(run(sum_loop(), data, iterations: @chunk + 1)) == @chunk + 1
      assert_all_closed()
    end
  end
end

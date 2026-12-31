defmodule Axon.Loop.Fused do
  @moduledoc false

  import Nx.Defn

  alias Nx.Defn.Composite

  @default_chunk 32

  @doc """
  Validates and normalizes the `:fuse` option into a chunk size.
  """
  def chunk_size!(true), do: @default_chunk

  def chunk_size!(chunk) when is_integer(chunk) and chunk > 0, do: chunk

  def chunk_size!(invalid) do
    raise ArgumentError,
          "invalid value #{inspect(invalid)} for :fuse, expected true or a positive" <>
            " integer of the number of batches to fuse into a single computation"
  end

  ## Fused chunk

  defnp chunk(step_state, metrics, batches, log, counters, opts \\ []) do
    opts = keyword!(opts, [:batch_fn, :record?])
    {iteration, count} = counters

    while {step_state, metrics, batches, log, i = Nx.tensor(0, type: :s32), iteration, count},
          i < count do
      batch = index_batch(batches, i)
      {step_state, metrics} = apply_batch_fn(opts, batch, iteration + i, step_state, metrics)
      log = record_metrics(opts, log, metrics, i)
      {step_state, metrics, batches, log, i + 1, iteration, count}
    end
  end

  deftransformp index_batch(batches, i) do
    Composite.traverse(batches, & &1[i])
  end

  deftransformp apply_batch_fn(opts, batch, iteration, step_state, metrics) do
    opts[:batch_fn].(batch, iteration, step_state, metrics)
  end

  deftransformp record_metrics(opts, log, metrics, i) do
    if opts[:record?] do
      leaves = Composite.flatten_list([metrics])

      {log, []} =
        Composite.traverse(log, leaves, fn buffer, [metric | leaves] ->
          start = [i | List.duplicate(0, Nx.rank(metric))]
          {Nx.put_slice(buffer, start, Nx.new_axis(metric, 0)), leaves}
        end)

      log
    else
      log
    end
  end

  ## Loop integration

  @doc """
  Builds the function which runs a single fused chunk.

  `batch_fn` is the same batch function the unfused loop uses, so both paths run
  exactly the same step and metric computations.
  """
  def build_chunk_fn(batch_fn, record?, size) do
    opts = [batch_fn: batch_fn, record?: record?]

    fn step_state, metrics, batches, counters ->
      log =
        if record? do
          Composite.traverse(metrics, fn metric ->
            Nx.broadcast(
              Nx.tensor(0, type: Nx.type(metric)),
              Tuple.insert_at(Nx.shape(metric), 0, size)
            )
          end)
        else
          %{}
        end

      {state, metrics, _, log, _, _, _} = chunk(step_state, metrics, batches, log, counters, opts)
      {state, metrics, log}
    end
  end
end

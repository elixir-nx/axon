defmodule Axon.Loop.FusedBatches do
  @moduledoc false

  # Groups the data of a fused loop into chunks and stacks each chunk.

  alias Nx.Defn.Composite

  # The data is enumerated with a plain reduction rather than suspended and
  # resumed: resuming loses the last element of a Stream.take/2, and a plain
  # reduction lets the enumerable release its resources on halts and errors.
  def reduce_while(data, chunk_size, acc, fun) do
    data
    |> Stream.chunk_every(chunk_size)
    |> Enum.reduce_while(acc, fun)
  end

  # A chunk which ends the data is padded to a full chunk, so that every chunk
  # has the same shape and the loop compiles only once.
  def stack([first | rest] = batches, chunk_size) do
    # Checked before flattening, which drops map keys, and before Nx.stack/1,
    # which would promote mismatched types
    Enum.each(rest, &check_compatible!(first, &1))

    padding = List.duplicate(List.last(batches), chunk_size - length(batches))

    leaves =
      (batches ++ padding)
      |> Enum.map(&Composite.flatten_list([&1]))
      |> Enum.zip_with(&Nx.stack/1)

    {stacked, []} = Composite.traverse(first, leaves, fn _, [leaf | rest] -> {leaf, rest} end)
    stacked
  end

  defp check_compatible!(first, batch) do
    unless Nx.compatible?(first, batch) do
      raise ArgumentError,
            "cannot fuse a loop over batches of different shapes or types, all batches" <>
              " must match because a fused loop stacks them into a single tensor." <>
              "\n\nExpected:\n\n#{inspect(Nx.to_template(first))}" <>
              "\n\nGot:\n\n#{inspect(Nx.to_template(batch))}"
    end
  end
end

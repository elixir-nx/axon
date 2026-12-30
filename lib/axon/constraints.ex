defmodule Axon.Constraints do
  @moduledoc """
  Parameter constraints.

  Constraints are applied to trainable parameters after each optimizer
  update, keeping them inside a feasible region such as a maximum norm
  or non-negativity. They are declared per parameter with the
  `:constraint` option of `Axon.param/3`, or attached to an existing
  model state with `Axon.ModelState.constrain/3`, and applied by
  `Axon.Loop.train_step/4` after every update.

  Constraints are never applied at initialization, to frozen parameters,
  or to layer state such as batch normalization statistics.

  The functions in this module return arity-1 functions which take a
  parameter tensor and return the constrained tensor, with the same
  type as the input:

      constraint = Axon.Constraints.max_norm(max: 2.0)
      constraint.(kernel)

  You may use these functions from within `defn` or outside.

  ## Norm constraints

  `max_norm/1`, `unit_norm/1` and `min_max_norm/1` rescale each vector or
  matrix selected by `:axes` as a whole, keeping its direction.
  The default, `axes: [0]`, constrains the incoming weights of each
  output unit of a dense kernel of shape `{in, out}`. For
  a convolution kernel in the default channels-last layout, such as
  `{height, width, in, out}`, pass `axes: [0, 1, 2]` to get one norm per
  output filter.

  Vectors and matrices with zero norm are left unchanged. For norms
  other than L2, rescaling can differ from the Euclidean projection
  onto the norm ball.

  Half precision parameters are computed in `f32` and rounded back, so
  their resulting norms are only as accurate as their type allows.

  ## Common options

    * `:axes` - one axis selects a vector, two axes select a matrix in
      row and column order, and three or more axes are flattened into a
      vector. Each combination of the remaining axes is constrained
      independently. Defaults to `[0]`.

    * `:norm` - passed as `:ord` to `Nx.LinAlg.norm/2`. All orders that
      Nx supports for the selected vector or matrix are valid. Defaults
      to `2`. For example, `norm: 1` with `axes: [0]`
      uses the L1 norm of each column, while `norm: :nuclear` with
      `axes: [0, 1]` uses the sum of the matrix's singular values.

      Order `0` counts nonzero entries. Rescaling by the ratio of the
      target to this count generally leaves the count unchanged. Use
      `Axon.Pruning` to enforce sparsity.

    * `:eps` - lower bound for the norm used as a divisor when rescaling.
      When the norm is smaller than `:eps`, the scale factor is
      `target / eps` to limit amplification of near-zero noise.
      `max_norm/1` and `min_max_norm/1` leave inputs that already satisfy
      the constraint unchanged. `unit_norm/1` also scales inputs with
      unit norm when `:eps` is greater than `1.0`. Defaults to `0.0`.
  """
  import Nx.Defn

  @huge 18_446_744_073_709_551_616.0

  @doc """
  Constrains the norm of the parameter to be at most `:max`.

  Only vectors and matrices whose norm exceeds `:max` are rescaled.

  ## Options

    * `:max` - maximum norm. Defaults to `2.0`.

  See also the [common options](#module-common-options). `:eps` only has
  an effect here if it is greater than `:max`.

  ## Examples

      iex> constraint = Axon.Constraints.max_norm(max: 2.5)
      iex> constraint.(Nx.tensor([[3.0, 0.0], [4.0, 0.5]]))
      #Nx.Tensor<
        f32[2][2]
        [
          [1.5, 0.0],
          [2.0, 0.5]
        ]
      >

  Using the L1 norm:

      iex> constraint = Axon.Constraints.max_norm(max: 1.0, norm: 1)
      iex> constraint.(Nx.tensor([[3.0], [-1.0]]))
      #Nx.Tensor<
        f32[2][1]
        [
          [0.75],
          [-0.25]
        ]
      >
  """
  def max_norm(opts \\ []) do
    fn x -> max_norm_impl(x, opts) end
  end

  defnp max_norm_impl(x, opts \\ []) do
    opts = keyword!(opts, max: 2.0, axes: [0], norm: 2, eps: 0.0)
    wide = widen(x)
    {direction, length, norms} = decompose(wide, opts)
    rescaled = rescale(wide, direction, length, norms, opts[:max], opts[:eps])

    Nx.as_type(Nx.select(norms > opts[:max], rescaled, wide), Nx.type(x))
  end

  @doc """
  Constrains the parameter to be non-negative.

  ## Examples

      iex> constraint = Axon.Constraints.non_negative()
      iex> constraint.(Nx.tensor([[-1.0, 2.0], [3.0, -4.0]]))
      #Nx.Tensor<
        f32[2][2]
        [
          [0.0, 2.0],
          [3.0, 0.0]
        ]
      >
  """
  def non_negative() do
    &non_negative_impl/1
  end

  defnp non_negative_impl(x) do
    Nx.max(x, 0)
  end

  @doc """
  Constrains the parameter to have unit norm.

  ## Options

  See the [common options](#module-common-options).

  ## Examples

      iex> constraint = Axon.Constraints.unit_norm(norm: :inf)
      iex> constraint.(Nx.tensor([[0.0, 2.0], [0.0, -4.0]]))
      #Nx.Tensor<
        f32[2][2]
        [
          [0.0, 0.5],
          [0.0, -1.0]
        ]
      >
  """
  def unit_norm(opts \\ []) do
    fn x -> unit_norm_impl(x, opts) end
  end

  defnp unit_norm_impl(x, opts \\ []) do
    opts = keyword!(opts, axes: [0], norm: 2, eps: 0.0)
    wide = widen(x)
    {direction, length, norms} = decompose(wide, opts)

    Nx.as_type(rescale(wide, direction, length, norms, 1.0, opts[:eps]), Nx.type(x))
  end

  @doc """
  Constrains the norm of the parameter to be between `:min` and `:max`.

  Only vectors and matrices whose norm lies outside `[min, max]` are
  rescaled toward the nearest bound. With `rate: 1.0` the full rescaling
  is applied. Smaller rates blend the original and rescaled values,
  and `rate: 0.0` leaves the input unchanged.

  ## Options

    * `:min` - minimum norm. Defaults to `0.0`.

    * `:max` - maximum norm. Defaults to `1.0`.

    * `:rate` - rate at which to enforce the constraint, between `0.0`
      and `1.0`. Defaults to `1.0`.

  See also the [common options](#module-common-options).

  ## Examples

      iex> constraint = Axon.Constraints.min_max_norm(min: 8.0, max: 16.0)
      iex> constraint.(Nx.tensor([[4.0, 32.0, 10.0]]))
      #Nx.Tensor<
        f32[1][3]
        [
          [8.0, 16.0, 10.0]
        ]
      >
  """
  def min_max_norm(opts \\ []) do
    fn x -> min_max_norm_impl(x, opts) end
  end

  defnp min_max_norm_impl(x, opts \\ []) do
    opts = keyword!(opts, min: 0.0, max: 1.0, rate: 1.0, axes: [0], norm: 2, eps: 0.0)
    wide = widen(x)
    {direction, length, norms} = decompose(wide, opts)
    target = Nx.clip(norms, opts[:min], opts[:max])
    rescaled = rescale(wide, direction, length, norms, target, opts[:eps])
    # Written as a blend so that a rate of zero returns the input exactly
    blended = (1 - opts[:rate]) * wide + opts[:rate] * rescaled

    Nx.as_type(Nx.select(target == norms, wide, blended), Nx.type(x))
  end

  deftransformp widen(x) do
    Nx.as_type(x, Nx.Type.merge(Nx.type(x), {:f, 32}))
  end

  # Order zero counts nonzero entries and does not scale with the input.
  deftransformp decompose(x, opts) do
    axes = Enum.map(opts[:axes] || Nx.axes(x), &Nx.axis_index(x, &1))

    case opts[:norm] do
      0 ->
        count = norm(x, 0, axes)
        {x, count, count}

      order ->
        {direction, scale} = normalize(x, axes: axes)
        length = norm(direction, order, axes)
        {direction, length, Nx.multiply(scale, length)}
    end
  end

  # Keep a separate direction even when the full norm overflows.
  # XLA divides by a broadcast value by multiplying by its reciprocal, which is
  # flushed to zero near the largest finite value, so huge vectors and their
  # scale are both shrunk before dividing.
  defnp normalize(x, opts \\ []) do
    scale = Nx.reduce_max(Nx.abs(x), axes: opts[:axes], keep_axes: true)
    scale = Nx.select(scale == 0, 1, scale)
    shrink = Nx.select(scale > @huge, 1 / @huge, 1)
    {x * shrink / (scale * shrink), scale}
  end

  # Batch the independent slices so Nx sees one vector or matrix at a time.
  # Restore singleton axes in their original positions for broadcasting.
  defp norm(x, order, axes) do
    shape =
      case Enum.map(axes, &Nx.axis_size(x, &1)) do
        [rows, cols] -> {rows, cols}
        sizes -> {Enum.product(sizes)}
      end

    output_shape = Enum.reduce(axes, Nx.shape(x), &put_elem(&2, &1, 1))

    x
    |> Nx.transpose(axes: (Nx.axes(x) -- axes) ++ axes)
    |> Nx.revectorize([slice: :auto], target_shape: shape)
    |> Nx.LinAlg.norm(ord: order)
    |> Nx.revectorize(x.vectorized_axes, target_shape: output_shape, target_names: Nx.names(x))
  end

  defnp rescale(x, direction, length, norms, target, eps) do
    zero = length == 0
    length = Nx.select(zero, 1, length)
    below_eps = norms < eps
    divisor = Nx.select(below_eps, eps, 1)
    scaled = Nx.select(below_eps, x * (target / divisor), direction * (target / length))
    Nx.select(zero, x, scaled)
  end
end

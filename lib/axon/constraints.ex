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

  `max_norm/1`, `unit_norm/1` and `min_max_norm/1` compute one norm per
  vector spanning the given `:axes`, and rescale each vector as a whole,
  keeping its direction. The default, `axes: [0]`, constrains the incoming
  weights of every output unit of a dense kernel of shape `{in, out}`. For
  a convolution kernel in the default channels-last layout, such as
  `{height, width, in, out}`, pass `axes: [0, 1, 2]` to get one norm per
  output filter.

  The norm is Euclidean (L2) unless `:norm` says otherwise. For other
  norms, rescaling is not the same as the Euclidean projection onto the
  norm ball.

  Zero vectors are left as zeros, as they have no direction to rescale.
  Half precision parameters are computed in `f32` and rounded back, so
  their resulting norms are only as accurate as their type allows.

  ## Common options

    * `:axes` - axes to compute the norm over. Defaults to `[0]`.

    * `:norm` - order of the norm: a number greater than or equal to `1`,
      such as `1` or `2`, or `:inf` for the largest absolute value.
      Defaults to `2`.

    * `:eps` - lower bound for the norm used as a divisor when rescaling.
      A vector with a smaller norm is multiplied by `target / eps`, where
      `target` is the norm the constraint asks for, so it ends up short of
      `target` instead of having near-zero noise amplified. `max_norm/1` and
      `min_max_norm/1` never change a vector which already satisfies them,
      while `unit_norm/1` also scales a unit vector when `:eps` is greater
      than `1.0`. Defaults to `0.0`.
  """
  import Nx.Defn

  @huge 18_446_744_073_709_551_616.0

  @doc """
  Constrains the norm of the parameter to be at most `:max`.

  Vectors whose norm exceeds `:max` are rescaled to have norm
  `:max`; all other vectors are left unchanged.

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

  Vectors whose norm lies outside `[min, max]` are rescaled toward the
  nearest bound; all other vectors are left unchanged. `:rate` controls
  how strictly the constraint is enforced on each application: with
  `rate: 1.0` norms are clipped exactly, smaller rates only move the
  vector part of the way there, and `rate: 0.0` leaves it unchanged.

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

  # Dividing by the largest magnitude first keeps the powers in the norm from
  # overflowing or underflowing. Nx.LinAlg.norm only takes rank 1 and 2.
  # XLA divides by a broadcast value by multiplying by its reciprocal, which is
  # flushed to zero near the largest finite value, so huge vectors and their
  # scale are both shrunk before dividing.
  defnp decompose(x, opts \\ []) do
    scale = Nx.reduce_max(Nx.abs(x), axes: opts[:axes], keep_axes: true)
    scale = Nx.select(scale == 0, 1, scale)
    shrink = Nx.select(scale > @huge, 1 / @huge, 1)
    direction = x * shrink / (scale * shrink)
    length = vector_norm(direction, opts[:norm], opts[:axes])

    {direction, length, scale * length}
  end

  deftransformp vector_norm(x, order, axes) do
    opts = [axes: axes, keep_axes: true]

    case order do
      :inf ->
        Nx.reduce_max(Nx.abs(x), opts)

      2 ->
        Nx.sqrt(Nx.sum(Nx.multiply(x, x), opts))

      p when is_number(p) and p >= 1 ->
        x |> Nx.abs() |> Nx.pow(p) |> Nx.sum(opts) |> Nx.pow(1 / p)

      other ->
        raise ArgumentError,
              "expected :norm to be a number >= 1 or :inf, got: #{inspect(other)}"
    end
  end

  defnp rescale(x, direction, length, norms, target, eps) do
    length = Nx.select(length == 0, 1, length)
    below_eps = norms < eps
    divisor = Nx.select(below_eps, eps, 1)
    Nx.select(below_eps, x * (target / divisor), direction * (target / length))
  end
end

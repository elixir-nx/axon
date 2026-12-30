defmodule Axon.ConstraintsTest do
  use Axon.Case, async: true

  doctest Axon.Constraints

  defmodule InDefn do
    import Nx.Defn

    defn apply_constraint(constraint, x), do: constraint.(x)
  end

  # Column norms are 5 and 1
  @x Nx.tensor([[3.0, 0.0], [4.0, 1.0]])

  describe "max_norm/1" do
    test "rescales vectors whose norm exceeds max" do
      expected = Nx.tensor([[0.6, 0.0], [0.8, 1.0]])
      assert_all_close(Axon.Constraints.max_norm(max: 1.0).(@x), expected, atol: 1.0e-5)
    end

    test "leaves vectors within max alone" do
      assert_all_close(Axon.Constraints.max_norm(max: 10.0).(@x), @x, atol: 1.0e-5)
    end

    test "computes norms over the given axes" do
      s = :math.sqrt(17.0)

      assert_all_close(
        Axon.Constraints.max_norm(max: 1.0, axes: [1]).(@x),
        Nx.tensor([[1.0, 0.0], [4.0 / s, 1.0 / s]]),
        atol: 1.0e-5
      )
    end
  end

  describe "unit_norm/1" do
    test "rescales every vector to unit norm" do
      assert_all_close(Axon.Constraints.unit_norm().(@x), Nx.tensor([[0.6, 0.0], [0.8, 1.0]]),
        atol: 1.0e-5
      )
    end
  end

  describe "non_negative/0" do
    test "clips negative entries to zero" do
      x = Nx.tensor([[-1.0, 2.0], [3.0, -4.0]])
      assert_equal(Axon.Constraints.non_negative().(x), Nx.tensor([[0.0, 2.0], [3.0, 0.0]]))
    end

    test "preserves the parameter type" do
      x = Nx.tensor([[-1.0, 2.0], [3.0, -4.0]], type: {:bf, 16})
      out = Axon.Constraints.non_negative().(x)
      assert Nx.type(out) == {:bf, 16}
      assert_equal(out, Nx.tensor([[0.0, 2.0], [3.0, 0.0]], type: {:bf, 16}))
    end
  end

  describe "min_max_norm/1" do
    test "rescales vectors outside of [min, max]" do
      assert_all_close(
        Axon.Constraints.min_max_norm(min: 2.0, max: 4.0).(@x),
        Nx.tensor([[2.4, 0.0], [3.2, 2.0]]),
        atol: 1.0e-5
      )
    end

    test "moves norms toward the feasible region according to rate" do
      assert_all_close(
        Axon.Constraints.min_max_norm(min: 2.0, max: 4.0, rate: 0.5).(@x),
        Nx.tensor([[2.7, 0.0], [3.6, 1.5]]),
        atol: 1.0e-5
      )
    end
  end

  describe "numerical behavior" do
    for type <- [:f16, :bf16] do
      test "norm constraints keep the #{type} type" do
        x = Nx.tensor([[0.5, 3.0], [0.5, 4.0]], type: unquote(type))

        for constraint <- [
              Axon.Constraints.max_norm(),
              Axon.Constraints.unit_norm(),
              Axon.Constraints.min_max_norm()
            ] do
          assert Nx.type(constraint.(x)) == Nx.type(x)
        end
      end
    end

    test "handles f16 vectors whose squares leave the f16 range" do
      x = Nx.tensor([[0.0001, 300.0]], type: :f16)
      ones = Nx.tensor([[1.0, 1.0]], type: :f16)

      assert_all_close(Axon.Constraints.unit_norm().(x), ones, atol: 1.0e-3)

      assert_all_close(
        Axon.Constraints.max_norm(max: 1.0).(x),
        Nx.tensor([[0.0001, 1.0]], type: :f16),
        atol: 1.0e-6
      )

      assert_all_close(
        Axon.Constraints.min_max_norm(min: 0.5, max: 1.0).(x),
        Nx.tensor([[0.5, 1.0]], type: :f16),
        atol: 1.0e-3
      )
    end

    test "keeps the direction of very large and very small f32 vectors" do
      x = Nx.tensor([[3.0e20, 3.0e-21], [4.0e20, 4.0e-21]])
      expected = Nx.tensor([[0.6, 0.6], [0.8, 0.8]])

      for norm <- [2, 3] do
        out = Axon.Constraints.unit_norm(norm: norm).(x)
        length = :math.pow(:math.pow(0.6, norm) + :math.pow(0.8, norm), 1 / norm)
        assert_all_close(out, Nx.divide(expected, length), atol: 1.0e-5)
      end
    end

    test "rescales f32 vectors close to the largest finite value" do
      x = Nx.tensor([[9.0e37, 3.0e38], [9.0e37, 3.0e38]])
      expected = Nx.broadcast(0.70710678, {2, 2})

      for constraint <- [
            Axon.Constraints.max_norm(max: 1.0),
            Axon.Constraints.unit_norm(),
            Axon.Constraints.min_max_norm(max: 1.0)
          ] do
        assert_all_close(constraint.(x), expected, atol: 1.0e-5)
      end
    end

    test "leaves feasible vectors exactly as they are" do
      x = Nx.tensor([[1.0e-8, 0.3], [2.0e-9, 0.1]])

      assert_equal(Axon.Constraints.max_norm(max: 1.0).(x), x)
      assert_equal(Axon.Constraints.min_max_norm().(x), x)
      assert_equal(Axon.Constraints.max_norm(max: 1.0, eps: 0.5).(x), x)
    end

    test "a zero rate leaves infeasible vectors exactly as they are" do
      x = Nx.tensor([[1.0e-8, 30.0], [2.0e-9, 0.1]])
      assert_equal(Axon.Constraints.min_max_norm(min: 0.5, rate: 0.0).(x), x)
    end

    test "leaves zero vectors as zeros" do
      x = Nx.tensor([[0.0], [0.0]])

      assert_equal(Axon.Constraints.unit_norm().(x), x)
      assert_equal(Axon.Constraints.min_max_norm(min: 1.0).(x), x)
    end

    test "constrains each filter of a convolution kernel" do
      # Shape {1, 2, 1, 2}: the filters have norms 5 and 0.5
      x = Nx.tensor([[[[3.0, 0.3]], [[4.0, 0.4]]]])

      assert_all_close(
        Axon.Constraints.max_norm(max: 1.0, axes: [0, 1, 2]).(x),
        Nx.tensor([[[[0.6, 0.3]], [[0.8, 0.4]]]]),
        atol: 1.0e-5
      )
    end

    test "supports vectorized tensors" do
      x = Nx.vectorize(Nx.tensor([[[3.0], [4.0]], [[0.3], [0.4]]]), :member)
      out = Axon.Constraints.max_norm(max: 1.0).(x)

      assert out.vectorized_axes == x.vectorized_axes

      assert_all_close(
        Nx.devectorize(out),
        Nx.tensor([[[0.6], [0.8]], [[0.3], [0.4]]]),
        atol: 1.0e-5
      )
    end
  end

  describe ":norm and :eps" do
    test "supports the L1 and infinity norms" do
      x = Nx.tensor([[3.0], [-4.0]])

      assert_all_close(
        Axon.Constraints.unit_norm(norm: 1).(x),
        Nx.tensor([[3 / 7], [-4 / 7]]),
        atol: 1.0e-6
      )

      assert_all_close(
        Axon.Constraints.min_max_norm(min: 8.0, max: 10.0, norm: :inf).(x),
        Nx.tensor([[6.0], [-8.0]]),
        atol: 1.0e-5
      )
    end

    test "eps bounds the divisor for vectors with a smaller norm" do
      x = Nx.tensor([[0.001, 3.0], [0.0, 4.0]])

      assert_all_close(
        Axon.Constraints.unit_norm(eps: 0.01).(x),
        Nx.tensor([[0.1, 0.6], [0.0, 0.8]]),
        atol: 1.0e-6
      )
    end

    test "delegates vector orders to Nx independently for each column" do
      x = Nx.tensor([[3.0, 2.0], [4.0, 1.0]])

      for order <- [nil, 1, 2, 3, -1, -2, :inf, :neg_inf] do
        norms = for col <- [x[[.., 0]], x[[.., 1]]], do: Nx.LinAlg.norm(col, ord: order)
        expected = Nx.divide(x, Nx.stack(norms))

        assert_all_close(Axon.Constraints.unit_norm(norm: order).(x), expected, atol: 1.0e-5)
      end
    end

    test "uses the nonzero count directly for order zero" do
      assert_all_close(
        Axon.Constraints.max_norm(norm: 0, max: 1.0).(@x),
        Nx.tensor([[1.5, 0.0], [2.0, 1.0]])
      )
    end

    test "leaves nonzero vectors with zero norm unchanged" do
      x = Nx.tensor([0.0, 4.0])
      assert_equal(Axon.Constraints.unit_norm(norm: :neg_inf).(x), x)
    end

    test "two axes select Nx matrix norms" do
      for order <- [:frobenius, :nuclear, :inf, :neg_inf, 1, -1, 2, -2] do
        expected = Nx.divide(@x, Nx.LinAlg.norm(@x, ord: order))
        constraint = Axon.Constraints.unit_norm(norm: order, axes: [0, 1])
        assert_all_close(InDefn.apply_constraint(constraint, @x), expected, atol: 1.0e-5)
      end
    end

    test "matrix axes preserve their order across named, vectorized batches" do
      x =
        Nx.tensor([[[[1.0, 2.0], [0.0, 1.0]], [[3.0, 4.0], [1.0, 0.0]]]],
          names: [:member, :row, :batch, :col]
        )
        |> Nx.vectorize(:member)

      # Each transposed matrix's maximum column sum is the original's maximum row sum.
      constraint = Axon.Constraints.max_norm(norm: 1, max: 1.0, axes: [-1, :row])
      out = constraint.(x)
      assert out.vectorized_axes == x.vectorized_axes
      assert Nx.names(out) == Nx.names(x)
      assert_all_close(out, Nx.divide(x, Nx.tensor([[7.0], [1.0]])), atol: 1.0e-5)
    end

    test "Nx validates orders against the selected rank" do
      assert_raise ArgumentError, ~r/:frobenius/, fn ->
        Axon.Constraints.max_norm(norm: :frobenius).(@x)
      end

      assert_raise ArgumentError, ~r/invalid :ord/, fn ->
        Axon.Constraints.max_norm(norm: 3, axes: [0, 1]).(@x)
      end
    end

    test "options work inside defn" do
      assert_all_close(
        InDefn.apply_constraint(Axon.Constraints.unit_norm(norm: :inf, eps: 0.0), @x),
        Nx.tensor([[0.75, 0.0], [1.0, 1.0]]),
        atol: 1.0e-6
      )
    end
  end

  describe "inside defn" do
    test "constraints are callable from defn" do
      x = Nx.tensor([[-1.0, 2.0], [3.0, -4.0]])

      assert_equal(
        InDefn.apply_constraint(Axon.Constraints.non_negative(), x),
        Nx.tensor([[0.0, 2.0], [3.0, 0.0]])
      )

      assert_all_close(
        InDefn.apply_constraint(Axon.Constraints.max_norm(max: 1.0), @x),
        Nx.tensor([[0.6, 0.0], [0.8, 1.0]]),
        atol: 1.0e-5
      )
    end
  end
end

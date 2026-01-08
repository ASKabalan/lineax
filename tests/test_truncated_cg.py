# Copyright 2023 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import pytest


def test_truncated_cg_positive_definite():
    """Test TruncatedCG on a positive definite matrix - should work like regular CG."""
    key = jr.PRNGKey(0)
    n = 10

    # Create a positive definite matrix
    A = jr.normal(key, (n, n))
    A = A @ A.T + jnp.eye(n)  # Make it positive definite

    operator = lx.MatrixLinearOperator(A)
    vector = jr.normal(jr.PRNGKey(1), (n,))

    # Solve with TruncatedCG
    solution_tcg = lx.linear_solve(
        operator, vector, solver=lx.TruncatedCG(rtol=1e-6, atol=1e-6)
    )

    # Should complete without NaN
    assert jnp.all(jnp.isfinite(solution_tcg.value))

    # Should not detect negative curvature
    assert not solution_tcg.stats["negative_curvature"]

    # Should be successful
    assert solution_tcg.result == lx.RESULTS.successful

    # Check solution accuracy
    residual = A @ solution_tcg.value - vector
    assert jnp.linalg.norm(residual) < 1e-4


def test_truncated_cg_negative_curvature():
    """Test TruncatedCG with a matrix that has negative eigenvalues."""
    n = 5

    # Create a matrix with negative eigenvalues
    # Eigenvalues: [-2, -1, 1, 2, 3]
    eigenvalues = jnp.array([-2.0, -1.0, 1.0, 2.0, 3.0])
    key = jr.PRNGKey(42)
    Q, _ = jnp.linalg.qr(jr.normal(key, (n, n)))
    A = Q @ jnp.diag(eigenvalues) @ Q.T

    operator = lx.MatrixLinearOperator(A)
    vector = jr.normal(jr.PRNGKey(1), (n,))

    # Solve with TruncatedCG
    solution = lx.linear_solve(
        operator, vector, solver=lx.TruncatedCG(rtol=1e-6, atol=1e-6), throw=False
    )

    # Should complete without NaN (important!)
    assert jnp.all(jnp.isfinite(solution.value))

    # Should detect negative curvature
    assert solution.stats["negative_curvature"]

    # Should return breakdown status
    assert solution.result == lx.RESULTS.breakdown


def test_truncated_cg_indefinite_matrix():
    """Test TruncatedCG with an indefinite matrix (saddle point)."""
    # Simple indefinite matrix
    A = jnp.array([[1.0, 0.0], [0.0, -1.0]])

    operator = lx.MatrixLinearOperator(A)
    vector = jnp.array([1.0, 1.0])

    solution = lx.linear_solve(
        operator, vector, solver=lx.TruncatedCG(rtol=1e-6, atol=1e-6), throw=False
    )

    # Should handle gracefully
    assert jnp.all(jnp.isfinite(solution.value))


def test_truncated_cg_vs_standard_cg():
    """Verify that standard CG fails on indefinite matrix while TruncatedCG handles it."""
    n = 5

    # Create indefinite matrix
    eigenvalues = jnp.array([-1.0, 1.0, 2.0, 3.0, 4.0])
    key = jr.PRNGKey(42)
    Q, _ = jnp.linalg.qr(jr.normal(key, (n, n)))
    A = Q @ jnp.diag(eigenvalues) @ Q.T

    operator = lx.MatrixLinearOperator(A)
    vector = jr.normal(jr.PRNGKey(1), (n,))

    # Standard CG should raise an error
    with pytest.raises(ValueError, match="positive or negative definite"):
        lx.linear_solve(operator, vector, solver=lx.CG(rtol=1e-6, atol=1e-6))

    # TruncatedCG should handle it (may hit negative curvature)
    solution = lx.linear_solve(
        operator, vector, solver=lx.TruncatedCG(rtol=1e-6, atol=1e-6), throw=False
    )
    assert jnp.all(jnp.isfinite(solution.value))


def test_truncated_cg_max_steps():
    """Test that max_steps parameter works correctly."""
    key = jr.PRNGKey(0)
    n = 10

    # Create a positive definite matrix
    A = jr.normal(key, (n, n))
    A = A @ A.T + jnp.eye(n)

    operator = lx.MatrixLinearOperator(A)
    vector = jr.normal(jr.PRNGKey(1), (n,))

    # Solve with very limited steps
    solution = lx.linear_solve(
        operator, vector, solver=lx.TruncatedCG(rtol=0.0, atol=0.0, max_steps=3), throw=False
    )

    # Should stop at max_steps
    assert solution.stats["num_steps"] == 3
    assert solution.result == lx.RESULTS.successful  # No scale, so successful


def test_truncated_cg_convergence():
    """Test that TruncatedCG converges on well-conditioned PD problems."""
    key = jr.PRNGKey(0)
    n = 20

    # Create a well-conditioned positive definite matrix
    A = jr.normal(key, (n, n))
    A = A @ A.T + 5 * jnp.eye(n)  # Well-conditioned

    operator = lx.MatrixLinearOperator(A)
    vector = jr.normal(jr.PRNGKey(1), (n,))

    solution = lx.linear_solve(
        operator, vector, solver=lx.TruncatedCG(rtol=1e-8, atol=1e-8, max_steps=100)
    )

    # Should converge successfully
    assert solution.result == lx.RESULTS.successful
    assert not solution.stats["negative_curvature"]

    # Verify solution is accurate
    residual = A @ solution.value - vector
    assert jnp.linalg.norm(residual) < 1e-6


def test_truncated_cg_with_preconditioner():
    """Test TruncatedCG with a preconditioner."""
    key = jr.PRNGKey(0)
    n = 10

    # Create a positive definite matrix
    A = jr.normal(key, (n, n))
    A = A @ A.T + jnp.eye(n)

    # Simple diagonal preconditioner with explicit PSD tagging
    diag = jnp.diag(A)
    M_inv_diag = 1.0 / diag

    operator = lx.MatrixLinearOperator(A)
    # Tag the diagonal preconditioner as positive semidefinite
    preconditioner = lx.TaggedLinearOperator(
        lx.DiagonalLinearOperator(M_inv_diag),
        lx.positive_semidefinite_tag
    )
    vector = jr.normal(jr.PRNGKey(1), (n,))

    solution = lx.linear_solve(
        operator,
        vector,
        solver=lx.TruncatedCG(rtol=1e-6, atol=1e-6),
        options={"preconditioner": preconditioner},
    )

    # Should complete successfully
    assert solution.result == lx.RESULTS.successful
    assert jnp.all(jnp.isfinite(solution.value))

    # Verify solution
    residual = A @ solution.value - vector
    assert jnp.linalg.norm(residual) < 1e-4


def test_truncated_cg_with_initial_guess():
    """Test TruncatedCG with an initial guess."""
    key = jr.PRNGKey(0)
    n = 10

    A = jr.normal(key, (n, n))
    A = A @ A.T + jnp.eye(n)

    operator = lx.MatrixLinearOperator(A)
    vector = jr.normal(jr.PRNGKey(1), (n,))

    # Provide an initial guess
    y0 = jr.normal(jr.PRNGKey(2), (n,))

    solution = lx.linear_solve(
        operator,
        vector,
        solver=lx.TruncatedCG(rtol=1e-6, atol=1e-6),
        options={"y0": y0},
    )

    # Should complete successfully
    assert solution.result == lx.RESULTS.successful
    assert jnp.all(jnp.isfinite(solution.value))


def test_truncated_cg_zero_tolerance():
    """Test TruncatedCG with zero tolerance (only max_steps matters)."""
    key = jr.PRNGKey(0)
    n = 5

    A = jr.normal(key, (n, n))
    A = A @ A.T + jnp.eye(n)

    operator = lx.MatrixLinearOperator(A)
    vector = jr.normal(jr.PRNGKey(1), (n,))

    solution = lx.linear_solve(
        operator, vector, solver=lx.TruncatedCG(rtol=0.0, atol=0.0, max_steps=10)
    )

    # Should run for exactly max_steps
    assert solution.stats["num_steps"] == 10
    assert solution.result == lx.RESULTS.successful


def test_truncated_cg_nonsquare_matrix():
    """Test that TruncatedCG rejects non-square matrices."""
    key = jr.PRNGKey(0)

    # Create a non-square matrix
    A = jr.normal(key, (5, 3))

    operator = lx.MatrixLinearOperator(A)
    vector = jr.normal(jr.PRNGKey(1), (5,))

    # Should raise ValueError for non-square matrix
    with pytest.raises(ValueError, match="square matrices"):
        lx.linear_solve(operator, vector, solver=lx.TruncatedCG(rtol=1e-6, atol=1e-6))


def test_truncated_cg_stats():
    """Test that TruncatedCG returns proper statistics."""
    key = jr.PRNGKey(0)
    n = 5

    A = jr.normal(key, (n, n))
    A = A @ A.T + jnp.eye(n)

    operator = lx.MatrixLinearOperator(A)
    vector = jr.normal(jr.PRNGKey(1), (n,))

    solution = lx.linear_solve(
        operator, vector, solver=lx.TruncatedCG(rtol=1e-6, atol=1e-6, max_steps=20)
    )

    # Check stats structure
    assert "num_steps" in solution.stats
    assert "max_steps" in solution.stats
    assert "negative_curvature" in solution.stats

    # Check values
    assert isinstance(solution.stats["num_steps"], (int, jnp.integer, jnp.ndarray))
    assert solution.stats["max_steps"] == 20
    assert isinstance(solution.stats["negative_curvature"], (bool, jnp.bool_, jnp.ndarray))

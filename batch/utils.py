# ---------------------------------------------------------------------------
# JAX 64-bit policy
# ---------------------------------------------------------------------------
# JAX defaults to 32-bit arithmetic; 64-bit lives behind the global
# ``jax_enable_x64`` switch, which must be flipped before the first array is
# created. The switch is applied on demand -- only when a solver is actually
# asked for float64 -- so a float32 benchmark keeps JAX in its 32-bit mode.

def ensure_jax_float64(enable: bool) -> None:
    """Turn JAX 64-bit mode on when a solver needs float64.

    Only ever switches x64 *on*. Once enabled it is left on for the rest of
    the process, since float32 arrays are still created with an explicit
    dtype and are unaffected by the global flag.

    ``jax`` is imported lazily (inside this function) so that modules importing
    ``utils`` -- e.g. to run a non-JAX solver such as qoco-gpu in a minimal
    conda env -- do not need JAX installed unless a JAX solver is actually used.
    """
    import jax
    if enable and not bool(jax.config.read("jax_enable_x64")):
        jax.config.update("jax_enable_x64", True)
import numpy as np
import matplotlib.pyplot as plt


# Computational domain
NX = 400
NY = 160

# Circular obstacle
CX = 100
CY = NY // 2
R = 15

# Physical parameters (lattice units)
U0 = 0.06
RE = 60
D = 2 * R
NU = U0 * D / RE
TAU = 3 * NU + 0.5

# D2Q9 model
Q = 9

c = np.array([
    [ 0,  0],
    [ 1,  0],
    [ 0,  1],
    [-1,  0],
    [ 0, -1],
    [ 1,  1],
    [-1,  1],
    [-1, -1],
    [ 1, -1]
])

w = np.array([
    4/9,
    1/9, 1/9, 1/9, 1/9,
    1/36, 1/36, 1/36, 1/36
])


def macroscopic(f):
    """Calculate density and velocity from distribution functions."""
    rho = np.sum(f, axis=0)

    ux = np.sum(
        f * c[:, 0, None, None],
        axis=0
    ) / rho

    uy = np.sum(
        f * c[:, 1, None, None],
        axis=0
    ) / rho

    return rho, ux, uy


def equilibrium(rho, ux, uy):
    """Calculate the D2Q9 equilibrium distribution."""
    f_eq = np.zeros((Q, *rho.shape))
    u2 = ux**2 + uy**2

    for i in range(Q):
        cu = c[i, 0] * ux + c[i, 1] * uy

        f_eq[i] = w[i] * rho * (
            1 + 3 * cu
            + 4.5 * cu**2
            - 1.5 * u2
        )

    return f_eq


def collision(f, tau):
    """Perform the BGK collision step."""
    rho, ux, uy = macroscopic(f)
    f_eq = equilibrium(rho, ux, uy)

    return f - (f - f_eq) / tau


def streaming(f):
    """Stream distributions to neighboring nodes (periodic boundaries)."""
    f_new = np.empty_like(f)

    for i in range(Q):
        cx, cy = c[i]

        f_new[i] = np.roll(
            f[i],
            shift=(cy, cx),
            axis=(0, 1)
        )

    return f_new


def main():
    # Create the computational grid and obstacle mask
    x, y = np.meshgrid(np.arange(NX), np.arange(NY))
    obstacle = (x - CX)**2 + (y - CY)**2 <= R**2

    # Initial macroscopic fields
    rho = np.ones((NY, NX))
    ux = np.full((NY, NX), U0)
    uy = np.zeros((NY, NX))

    ux[obstacle] = 0
    uy[obstacle] = 0

    # Initialize the distribution functions
    f = equilibrium(rho, ux, uy)

    # Check the D2Q9 weights
    assert np.isclose(w.sum(), 1)

    # Test 1: recover the initial macroscopic fields
    rho_test, ux_test, uy_test = macroscopic(f)

    assert np.allclose(rho_test, rho)
    assert np.allclose(ux_test, ux)
    assert np.allclose(uy_test, uy)

    print("Macroscopic test passed")

    # Test 2: collision conserves local mass and momentum
    f_test = f.copy()
    f_test[1, 10, 10] += 0.001

    f_collision = collision(f_test, TAU)

    before = macroscopic(f_test)
    after = macroscopic(f_collision)

    for a, b in zip(before, after):
        assert np.allclose(a, b)

    print("Collision test passed")

    # Test 3: periodic streaming conserves total mass
    f_stream = streaming(f_collision)

    assert np.isclose(f_collision.sum(), f_stream.sum())

    print("Streaming test passed")
    print(f"Grid: {NX} x {NY}")
    print(f"Distribution shape: {f.shape}")
    print(f"Obstacle nodes: {obstacle.sum()}")
    print(f"Re = {RE}, nu = {NU:.4f}, tau = {TAU:.4f}")

    # Visualize the initial velocity field, not the test distributions.
    # Obstacle and open boundary conditions will be added in stage 3.
    rho, ux, uy = macroscopic(f)
    speed = np.sqrt(ux**2 + uy**2)
    masked_speed = np.ma.masked_where(obstacle, speed)

    fig, ax = plt.subplots(figsize=(12, 5))

    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("black")

    im = ax.imshow(
        masked_speed,
        origin="lower",
        cmap=cmap,
        extent=[-0.5, NX - 0.5, -0.5, NY - 0.5],
        vmin=0,
        vmax=U0
    )

    fig.colorbar(im, ax=ax, label="Velocity (lattice units)")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Initial velocity field — D2Q9")
    ax.set_aspect("equal")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()

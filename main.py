import argparse
import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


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

    ux = (f[1]+f[5]+f[8]-f[3]-f[6]-f[7]) / rho
    uy = (f[2]+f[5]+f[6]-f[4]-f[7]-f[8]) / rho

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


opposite = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6])
RHO_OUT = 1.0
STEPS_PER_FRAME = 20


def make_geometry():
    x, y = np.meshgrid(np.arange(NX), np.arange(NY))
    obstacle = (x-CX)**2 + (y-CY)**2 <= R**2
    solid = obstacle.copy()
    solid[0, :] = True
    solid[-1, :] = True
    return x, y, obstacle, solid


def make_bounce_masks(solid):
    """Find fluid nodes whose upstream neighbor is solid."""
    masks = []
    for cx, cy in c:
        mask = (~solid) & np.roll(solid, (cy, cx), axis=(0, 1))
        if cx > 0:
            mask[:, 0] = False
        elif cx < 0:
            mask[:, -1] = False
        masks.append(mask)
    return masks


def bounce_back(f_new, f_post, masks):
    """Half-way bounce-back at solid-fluid links."""
    for i in range(1, Q):
        mask = masks[i]
        f_new[i, mask] = f_post[opposite[i], mask]


def apply_inlet(f, u0):
    """Zou-He velocity inlet: ux = u0, uy = 0."""
    a = f[:, 1:-1, 0]
    rho = (a[0]+a[2]+a[4]+2*(a[3]+a[6]+a[7]))/(1-u0)
    a[1] = a[3] + (2/3)*rho*u0
    a[5] = a[7] + 0.5*(a[4]-a[2]) + rho*u0/6
    a[8] = a[6] + 0.5*(a[2]-a[4]) + rho*u0/6


def apply_outlet(f, rho_out):
    """Zou-He pressure outlet: rho = rho_out, uy = 0."""
    a = f[:, 1:-1, -1]
    ux = -1 + (a[0]+a[2]+a[4]+2*(a[1]+a[5]+a[8]))/rho_out
    a[3] = a[1] - (2/3)*rho_out*ux
    a[6] = a[8] + 0.5*(a[4]-a[2]) - rho_out*ux/6
    a[7] = a[5] + 0.5*(a[2]-a[4]) - rho_out*ux/6


def initialize(x, y, solid):
    rho = np.ones((NY, NX))
    ux = np.full((NY, NX), U0)
    # Small localized perturbation breaks exact up/down symmetry.
    uy = 0.001*np.exp(-((x-CX-2*R)**2+(y-CY)**2)/(2*R**2))
    ux[solid] = 0
    uy[solid] = 0
    return equilibrium(rho, ux, uy)


def step(f, solid, masks, tau=TAU):
    f_post = collision(f, tau)
    f_new = streaming(f_post)
    bounce_back(f_new, f_post, masks)
    apply_inlet(f_new, U0)
    apply_outlet(f_new, RHO_OUT)
    # Solid nodes are placeholders, not simulated fluid.
    f_new[:, solid] = w[:, None]
    return f_new


def check_boundaries(f):
    rho, ux, uy = macroscopic(f)
    np.testing.assert_allclose(ux[1:-1, 0], U0, atol=1e-12)
    np.testing.assert_allclose(uy[1:-1, 0], 0, atol=1e-12)
    np.testing.assert_allclose(rho[1:-1, -1], RHO_OUT, atol=1e-12)
    np.testing.assert_allclose(uy[1:-1, -1], 0, atol=1e-12)


def run_tests(f, solid, masks, tau=TAU):
    assert np.isclose(w.sum(), 1)
    assert np.array_equal(c[opposite], -c)
    rho, ux, uy = macroscopic(f)
    np.testing.assert_allclose(equilibrium(rho, ux, uy), f, atol=1e-12)
    f_test = f.copy()
    f_test[1, 10, 10] += 0.001
    f_post = collision(f_test, tau)
    for a, b in zip(macroscopic(f_test), macroscopic(f_post)):
        np.testing.assert_allclose(a, b, atol=1e-12)
    f_new = streaming(f_post)
    assert np.isclose(f_new.sum(), f_post.sum())
    bounce_back(f_new, f_post, masks)
    for i in range(1, Q):
        np.testing.assert_array_equal(f_new[i, masks[i]], f_post[opposite[i], masks[i]])
    check_boundaries(step(f, solid, masks, tau))
    print('Equilibrium, collision, streaming, bounce-back and boundary tests passed')


CS2 = 1 / 3
CS = np.sqrt(CS2)
DIAGNOSTIC_INTERVAL = 500
STREAMLINE_INTERVAL = 5


def vorticity(ux, uy, solid):
    """Compute curl(u)_z; mask nodes whose stencil touches solid."""
    omega = np.gradient(uy, axis=1) - np.gradient(ux, axis=0)
    invalid = solid.copy()
    invalid[1:, :] |= solid[:-1, :]
    invalid[:-1, :] |= solid[1:, :]
    invalid[:, 1:] |= solid[:, :-1]
    invalid[:, :-1] |= solid[:, 1:]
    return np.ma.array(omega, mask=invalid)


def flow_fields(f, solid):
    rho, ux, uy = macroscopic(f)
    return {
        'rho': rho,
        'ux': np.ma.array(ux, mask=solid),
        'uy': np.ma.array(uy, mask=solid),
        'speed': np.ma.array(np.hypot(ux, uy), mask=solid),
        'pressure': np.ma.array(CS2 * (rho - RHO_OUT), mask=solid),
        'vorticity': vorticity(ux, uy, solid),
    }


def test_fields():
    # Solid-body rotation: ux = -a*y, uy = a*x -> curl = 2*a.
    x, y = np.meshgrid(np.arange(12), np.arange(10))
    a = 0.02
    solid = np.zeros_like(x, dtype=bool)
    solid[4, 5] = True
    omega = vorticity(-a*y, a*x, solid)
    np.testing.assert_allclose(omega.compressed(), 2*a, atol=1e-12)
    assert omega.mask[4, 5] and omega.mask[4, 6]
    assert not omega.mask[0, 0]
    f = equilibrium(np.ones(x.shape), np.full(x.shape, U0), np.zeros(x.shape))
    fields = flow_fields(f, solid)
    np.testing.assert_allclose(fields['pressure'].compressed(), 0, atol=1e-12)
    np.testing.assert_allclose(fields['vorticity'].compressed(), 0, atol=1e-12)
    np.testing.assert_allclose(fields['speed'].compressed(), U0, atol=1e-12)
    print('Pressure and vorticity tests passed')


def diagnostics(f, solid, iteration, validate=True):
    if not np.isfinite(f).all():
        raise FloatingPointError(f'Non-finite distribution at step {iteration}')
    rho = f.sum(axis=0)
    fluid = ~solid
    if np.any(rho[fluid] <= 0):
        raise FloatingPointError(f'Non-positive density at step {iteration}')
    fields = flow_fields(f, solid)
    if validate:
        check_boundaries(f)
    ux, uy = fields['ux'], fields['uy']
    speed_max = float(fields['speed'].max())
    flux_in = float(np.sum(rho[1:-1, 0] * ux[1:-1, 0]))
    flux_out = float(np.sum(rho[1:-1, -1] * ux[1:-1, -1]))
    record = {
        'step': iteration,
        'mass': float(rho[fluid].sum()),
        'rho_min': float(rho[fluid].min()),
        'rho_max': float(rho[fluid].max()),
        'max_speed': speed_max,
        'max_mach': speed_max / CS,
        'flux_in': flux_in,
        'flux_out': flux_out,
        'relative_flux_imbalance': (flux_in - flux_out) / max(abs(flux_in), 1e-15),
        'max_abs_vorticity': float(np.ma.abs(fields['vorticity']).max()),
        'kinetic_energy': float(0.5 * np.sum(rho[fluid] * (ux[fluid]**2 + uy[fluid]**2))),
    }
    print(f"Step {iteration:5d}: rho=[{record['rho_min']:.5f}, "
          f"{record['rho_max']:.5f}], max speed={speed_max:.5f}, "
          f"Ma={record['max_mach']:.3f}, flux imbalance="
          f"{record['relative_flux_imbalance']:+.2%}")
    if record['max_mach'] > 0.3:
        print('Warning: high Mach number; weakly compressible approximation may be inaccurate')
    return record


def save_diagnostics(path, records):
    with open(path, 'w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(f'Diagnostics saved to {path}')


def setup_dashboard(x, y, fields, re):
    """Build four views with fixed color scales."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), constrained_layout=True)
    ax_speed, ax_pressure, ax_omega, ax_stream = axes.flat
    extent = [-0.5, NX-0.5, -0.5, NY-0.5]
    speed_cmap = plt.get_cmap('viridis').copy()
    signed_cmap = plt.get_cmap('RdBu_r').copy()
    speed_cmap.set_bad('black')
    signed_cmap.set_bad('black')

    def image(ax, data, cmap, vmin, vmax, title, label):
        im = ax.imshow(data, origin='lower', extent=extent, cmap=cmap,
                       vmin=vmin, vmax=vmax, interpolation='nearest')
        fig.colorbar(im, ax=ax, label=label, shrink=0.82,
                     extend='both' if vmin < 0 else 'max')
        ax.set_title(title)
        ax.set_xlabel('x [lu]')
        ax.set_ylabel('y [lu]')
        ax.set_aspect('equal')
        return im

    im_speed = image(ax_speed, fields['speed'], speed_cmap, 0, 2*U0,
                     'Speed and velocity vectors', '|u| [lu/ts]')
    pressure_limit = 3 * U0**2
    im_pressure = image(ax_pressure, fields['pressure'], signed_cmap,
                        -pressure_limit, pressure_limit,
                        'Gauge pressure', 'p - p_out [lattice units]')
    omega_limit = 6 * U0 / D
    im_omega = image(ax_omega, fields['vorticity'], signed_cmap,
                     -omega_limit, omega_limit,
                     'Vorticity', 'curl(u)_z [1/ts]')
    sample = (slice(4, None, 12), slice(4, None, 12))
    arrows = ax_speed.quiver(x[sample], y[sample], fields['ux'][sample],
                             fields['uy'][sample], color='white', alpha=0.8,
                             angles='xy', scale_units='xy', scale=U0/7,
                             width=0.0025, pivot='mid')
    title = fig.suptitle(f'D2Q9 cylinder flow | Re={re:g} | Step 0', fontsize=15)

    def draw_streamlines(current, iteration):
        ax_stream.clear()
        ax_stream.imshow(current['speed'], origin='lower', extent=extent,
                         cmap=speed_cmap, vmin=0, vmax=2*U0,
                         interpolation='nearest')
        ax_stream.streamplot(x[0], y[:, 0], current['ux'], current['uy'],
                             color='white', density=1.5, linewidth=0.65,
                             arrowsize=0.75)
        ax_stream.set(xlim=(extent[0], extent[1]), ylim=(extent[2], extent[3]),
                      xlabel='x [lu]', ylabel='y [lu]',
                      title=f'Instantaneous streamlines | Step {iteration}')
        ax_stream.set_aspect('equal')

    def refresh(current, iteration, update_streamlines=True):
        im_speed.set_data(current['speed'])
        im_pressure.set_data(current['pressure'])
        im_omega.set_data(current['vorticity'])
        arrows.set_UVC(current['ux'][sample], current['uy'][sample])
        title.set_text(f'D2Q9 cylinder flow | Re={re:g} | Step {iteration}')
        if update_streamlines:
            draw_streamlines(current, iteration)

    refresh(fields, 0)
    return fig, refresh


def main():
    parser = argparse.ArgumentParser(description='D2Q9 cylinder flow: stage 4')
    parser.add_argument('--steps', type=int, default=10000)
    parser.add_argument('--re', type=float, default=RE, help='Reynolds number')
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--save', type=str, default=None,
                        help='Save the final dashboard as PNG in headless mode')
    parser.add_argument('--csv', type=str, default=None,
                        help='Save numerical diagnostics as CSV')
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('--steps must be positive')
    if not np.isfinite(args.re) or args.re <= 0:
        parser.error('--re must be finite and positive')
    if args.save and not args.headless:
        parser.error('--save requires --headless')
    nu = U0 * D / args.re
    tau = 3 * nu + 0.5
    if not np.isfinite(tau) or tau <= 0.5:
        parser.error('Invalid relaxation time: tau must be finite and > 0.5')
    if tau < 0.55:
        print('Warning: tau is close to 0.5; BGK may become unstable at this resolution')
    if args.headless:
        plt.switch_backend('Agg')

    x, y, obstacle, solid = make_geometry()
    masks = make_bounce_masks(solid)
    f = initialize(x, y, solid)
    run_tests(f, solid, masks, tau)
    test_fields()
    print(f'Grid: {NX} x {NY}; obstacle nodes: {obstacle.sum()}')
    print(f'Re={args.re:g}, nu={nu:.5f}, tau={tau:.5f}')
    records = [diagnostics(f, solid, 0, validate=False)]
    iteration = 0

    def advance(count):
        nonlocal f, iteration
        for _ in range(count):
            f = step(f, solid, masks, tau)
            iteration += 1
            if iteration % DIAGNOSTIC_INTERVAL == 0 or iteration == args.steps:
                records.append(diagnostics(f, solid, iteration))

    if args.headless:
        advance(args.steps)
        if args.save:
            fields = flow_fields(f, solid)
            fig, refresh = setup_dashboard(x, y, fields, args.re)
            refresh(fields, iteration)
            fig.savefig(args.save, dpi=160)
            plt.close(fig)
        if args.csv:
            save_diagnostics(args.csv, records)
        return

    fig, refresh = setup_dashboard(x, y, flow_fields(f, solid), args.re)

    def update(frame):
        advance(min(STEPS_PER_FRAME, args.steps-iteration))
        refresh(flow_fields(f, solid), iteration,
                update_streamlines=(frame % STREAMLINE_INTERVAL == 0 or iteration == args.steps))
        return ()

    def init_animation():
        return ()

    frames = (args.steps+STEPS_PER_FRAME-1)//STEPS_PER_FRAME
    animation = FuncAnimation(fig, update, init_func=init_animation,
                              frames=frames, interval=30, blit=False,
                              repeat=False, cache_frame_data=False)
    try:
        plt.show()
    finally:
        if args.csv:
            if records[-1]['step'] != iteration:
                records.append(diagnostics(f, solid, iteration))
            save_diagnostics(args.csv, records)


if __name__ == '__main__':
    main()

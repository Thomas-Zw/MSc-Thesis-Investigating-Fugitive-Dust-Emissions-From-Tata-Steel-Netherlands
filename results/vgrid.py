import numpy as np
import matplotlib.pyplot as plt
import ls2d

vgrid = ls2d.grid.Grid_linear_stretched(kmax=72, dz0=12, alpha=0.0212)
zstart_buffer = 0.75 * vgrid.zsize

z = np.asarray(vgrid.z)
zh = np.zeros(z.size + 1)
for k in range(z.size):
    zh[k+1] = 2 * z[k] - zh[k]

fig, ax = plt.subplots(figsize=(3.5, 7))

ax.vlines(0, 0, zh[-1], color='k', lw=1.5)
ax.hlines(zh, -0.3, 0.3, color='k', lw=1, label='Layer boundary (zh)')
ax.text(0.35, zstart_buffer, 'buffer', color='r', va='bottom', fontsize=8)
ax.plot(np.zeros_like(z), z, 'o', color='tab:blue', ms=2, label='Cell centre (z)')
ax.axhline(zstart_buffer, color='r', ls='--', lw=1,
           label=f'Buffer start ({zstart_buffer:.0f} m)')

ax.set_xlim(-1, 1)
ax.set_xticks([])
ax.set_ylabel('z (m)')
ax.set_title(f'MicroHH vertical grid\nkmax={z.size}, zsize={vgrid.zsize:.0f} m', fontsize=10)
for s in ('top', 'right', 'bottom'):
    ax.spines[s].set_visible(False)

# Legend below the plot so it doesn't cover the grid.
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.02), fontsize=8, frameon=False)
#ax.legend(loc='upper left', fontsize=8)
plt.tight_layout()
plt.savefig('vertical_grid_ticks.png', dpi=150, bbox_inches='tight')
plt.show()

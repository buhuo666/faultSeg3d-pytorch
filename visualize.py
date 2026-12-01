
from pathlib import Path

import numpy as np
from cigvis import viserplot


ROOT = Path(__file__).resolve().parent

# 1. Load the data
gx = np.load(ROOT.parent / "F3.npy")
fp = np.load(ROOT / "results/F3/F3_fault.npy")

assert gx.shape == fp.shape

print("地震体尺寸:", gx.shape)
print("概率体尺寸:", fp.shape)

# 2. Set the slice positions
POS = [12, 9, 102]

# 3. Set the seismic amplitude display range
clim = np.percentile(gx, [2, 98]).tolist()

# 4. Hide low probabilities in the visualization only
mask = fp.copy()
mask[mask < 0.5] = 0

# 5. Create two browser servers
s1 = viserplot.create_server(8080)
s2 = viserplot.create_server(8081)

# Link the two views
viserplot.link_servers([s1, s2])

# 6. Display the original 3D seismic volume
nodes1 = viserplot.create_slices(
    gx,
    pos=POS,
    cmap="gray",
    clim=clim
)

# 7. Overlay the fault predictions on the seismic volume
nodes2 = viserplot.create_slices(
    gx,
    pos=POS,
    cmap="gray",
    clim=clim
)

nodes2 = viserplot.add_mask(
    nodes2,
    mask,
    cmap="jet",
    clim=[0, 1],
    alpha=0.8,
    excpt="min"
)

# 8. Display the volumes in the browser
viserplot.plot3D(
    nodes1,
    server=s1,
    run_app=False
)

viserplot.plot3D(
    nodes2,
    server=s2,
    run_app=False
)

viserplot.run()

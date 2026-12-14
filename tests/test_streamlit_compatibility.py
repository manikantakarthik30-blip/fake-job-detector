import numpy as np
import pyarrow as pa


def test_pyarrow_handles_the_pinned_numpy_runtime():
    table = pa.table({"score": np.array([0.25, 0.75], dtype=np.float64)})

    assert table.to_pydict() == {"score": [0.25, 0.75]}

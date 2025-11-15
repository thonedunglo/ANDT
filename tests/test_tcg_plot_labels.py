import matplotlib
matplotlib.use('Agg')

from tcdfkg.viz.tcg import plot_tcg

def test_plot_tcg_filters_labels(tmp_path):
    tcg = {
        "edges": [
            {"src": 0, "dst": 1, "score": 0.1},
            {"src": 2, "dst": 3, "score": 0.9},
        ]
    }
    out = tmp_path / 'plot.png'
    plot_tcg(tcg, out_path=str(out), top_edges=1, node_labels=['A', 'B', 'C', 'D'])
    assert out.exists()

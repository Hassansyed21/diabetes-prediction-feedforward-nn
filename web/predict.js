// Runs the trained PyTorch FeedForwardNN (8 -> 64 -> 32 -> 1) in plain JavaScript.
// Weights and StandardScaler values are exported from diabetes_model_with_scaler.pth.
(function (root) {
  function dense(x, W, b, relu) {
    const out = new Array(W.length);
    for (let i = 0; i < W.length; i++) {
      let s = b[i];
      const row = W[i];
      for (let j = 0; j < row.length; j++) s += row[j] * x[j];
      out[i] = relu ? Math.max(0, s) : s;
    }
    return out;
  }
  function predict(m, raw) {
    const x = raw.map((v, i) => (v - m.mean[i]) / m.scale[i]);
    const h1 = dense(x, m['fc1.weight'], m['fc1.bias'], true);
    const h2 = dense(h1, m['fc2.weight'], m['fc2.bias'], true);
    const logit = dense(h2, m['fc3.weight'], m['fc3.bias'], false)[0];
    return 1 / (1 + Math.exp(-logit));
  }
  const api = { predict };
  if (typeof module !== 'undefined') module.exports = api; else root.DiabetesModel = api;
})(this);

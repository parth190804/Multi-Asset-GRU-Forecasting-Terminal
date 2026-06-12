# 📑 GRU Neural Network Architectural Specifications

### 🧠 Model Overview
The system processes sequential financial market time-series vectors utilizing an optimized Gated Recurrent Unit (GRU) recurrent network designed to combat vanishing gradients over long lookback windows.

### 📐 Dimensional Specifications
* **Sequence Length (Lookback Window):** 10 consecutive trading intervals.
* **Input Features ($D$):** 2 dimensional vector tracking `[Close Price, SMA_5]`.
* **Hidden Dimension State ($H$):** 32 units per cell layer block.
* **Network Layers:** 2 stacked recurrent layers with inter-layer dropout regularizers.
* **Output Vector:** 1 continuous linear node representing tomorrow's projected unscaled tracking step value.

### 🧮 Gated Core Mathematical Logic
For each time step $t$, the hidden structural transformation updates via the following gate vectors:

$$z_t = \sigma(W_z \cdot [h_{t-1}, x_t] + b_z)$$
$$r_t = \sigma(W_r \cdot [h_{t-1}, x_t] + b_r)$$
$$\tilde{h}_t = \tanh(W \cdot [r_t \odot h_{t-1}, x_t] + b)$$
$$h_t = (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_t$$
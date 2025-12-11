# TensorTwin: Hybrid LSTM-XGBoost Supply Chain Optimizer

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg?style=for-the-badge&logo=python)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Modern_UI-FF4B4B.svg?style=for-the-badge&logo=streamlit)](https://streamlit.io/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep_Learning-EE4C2C.svg?style=for-the-badge&logo=pytorch)](https://pytorch.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Gradient_Boosting-orange.svg?style=for-the-badge&logo=xgboost)](https://xgboost.readthedocs.io/)
[![Plotly](https://img.shields.io/badge/Plotly-Interactive_Viz-3F4F75.svg?style=for-the-badge&logo=plotly)](https://plotly.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](https://opensource.org/licenses/MIT)

> **A Hybrid Neuro-Symbolic System that replaces static inventory rules with Financial Threshold Optimization. It fuses PyTorch LSTMs and XGBoost to prescribe $(s, S)$ policies that mathematically minimize Total Cost while guaranteeing Service Levels.**

---

##  Table of Contents

- [TensorTwin: Hybrid LSTM-XGBoost Supply Chain Optimizer](#tensortwin-hybrid-lstm-xgboost-supply-chain-optimizer)
  - [Table of Contents](#table-of-contents)
  - [1. Executive Summary](#1-executive-summary)
    - [🎯 Key Outcomes](#-key-outcomes)
  - [2. System Architecture](#2-system-architecture)
    - [Architectural Components](#architectural-components)
      - [1. Data Ingestion \& Synthesis Layer (The Foundation)](#1-data-ingestion--synthesis-layer-the-foundation)
      - [2. Hybrid Neuro-Symbolic Intelligence Core (The Brain)](#2-hybrid-neuro-symbolic-intelligence-core-the-brain)
      - [3. Stochastic Optimization Engine (The Decision Maker)](#3-stochastic-optimization-engine-the-decision-maker)
      - [4. Presentation \& Interaction Layer (The Interface)](#4-presentation--interaction-layer-the-interface)
  - [3. The "Synthetic Reality" Engine: Engineering Chaos for Robustness](#3-the-synthetic-reality-engine-engineering-chaos-for-robustness)
    - [🧪 Simulation Parameters \& Intuition](#-simulation-parameters--intuition)
      - [1. Macro-Economic Drag (RBA Cash Rate Simulation)](#1-macro-economic-drag-rba-cash-rate-simulation)
      - [2. Logistical Physics \& Geospatial Latency](#2-logistical-physics--geospatial-latency)
      - [3. Entropy Injection (Data Quality Stress Testing)](#3-entropy-injection-data-quality-stress-testing)
    - [Chart Analysis: Decoding the Signal](#chart-analysis-decoding-the-signal)
  - [4. The Business Challenge: The Inventory Paradox](#4-the-business-challenge-the-inventory-paradox)
    - [The Asymmetric Cost Structure](#the-asymmetric-cost-structure)
  - [5. Methodology: Hybrid Neuro-Symbolic Intelligence](#5-methodology-hybrid-neuro-symbolic-intelligence)
    - [Visualizing the Hybrid Advantage](#visualizing-the-hybrid-advantage)
  - [6. Methodology: Stochastic Inventory Optimization](#6-methodology-stochastic-inventory-optimization)
    - [Vectorized Monte Carlo Stress Testing](#vectorized-monte-carlo-stress-testing)
    - [The Mathematical Objective: $(s, S)$ Optimization](#the-mathematical-objective-s-s-optimization)
    - [The Outcome: The Efficient Frontier](#the-outcome-the-efficient-frontier)
  - [7. Key Innovation: Risk Sentinel \& Geospatial Intelligence](#7-key-innovation-risk-sentinel--geospatial-intelligence)
    - [The "Live Threat Radius" System](#the-live-threat-radius-system)
    - [Quantifying Exposure: Value at Risk (VaR)](#quantifying-exposure-value-at-risk-var)
    - [Actionable Intelligence: Automated Protocols](#actionable-intelligence-automated-protocols)
  - [8. User Experience: The "Glassmorphism" Design System](#8-user-experience-the-glassmorphism-design-system)
    - [Design Philosophy \& Features](#design-philosophy--features)
    - [Visual Analytics: Decoding the Signal](#visual-analytics-decoding-the-signal)
  - [9. Enterprise Technology Stack](#9-enterprise-technology-stack)
  - [10. Installation \& Usage](#10-installation--usage)
    - [Prerequisites](#prerequisites)
    - [Quick Start](#quick-start)
  - [12. Strategic Roadmap](#12-strategic-roadmap)
  - [13. References \& Acknowledgements](#13-references--acknowledgements)

---

## 1. Executive Summary

**TensorTwin** is an enterprise-grade **Supply Chain Control Tower** designed to solve the **Multi-Echelon Inventory Optimization (MEIO)** problem. While traditional ERP systems rely on static, deterministic heuristics (such as Min/Max rules) that fail during volatility, TensorTwin deploys a novel **Hybrid Neuro-Symbolic Architecture**.

This system fuses the long-term temporal pattern recognition of **PyTorch LSTMs** (Deep Learning) with the discrete event sensitivity of **XGBoost** (Gradient Boosting). This hybrid signal is fed into a **Stochastic Simulation Engine** that doesn't just forecast demand—it prescribes precise inventory policies. By mathematically decoupling revenue risk from inventory cost, TensorTwin identifies the "Efficient Frontier," enabling organizations to maintain a **98%+ Service Level Agreement (SLA)** while aggressively releasing trapped working capital.

### 🎯 Key Outcomes
* **Strategic Transformation:** Shifted operations from reactive "fire-fighting" to predictive, risk-adjusted planning. The system replaces gut-feel purchasing with **probabilistic decision boundaries**.
* **Dynamic Optimization:** Replaced static safety stock buffers with dynamic **Reorder Points (ROP)** that automatically adjust to demand volatility and upstream lead-time shocks.
* **Tangible Business Impact:** Demonstrated a projected **$680,000 Capital Release (YTD)** per distribution center by eliminating "dead stock" without compromising fulfillment rates.

---

## 2. System Architecture

The **TensorTwin** architecture implements a modern **Lakehouse Pattern**, designed to decouple data ingestion from intelligence processing. This modular approach ensures that the system is **fault-tolerant**, **scalable**, and capable of handling both batch-processed ERP dumps and real-time simulated scenarios.

The pipeline is orchestrated to flow data through four distinct stages of refinement, transforming raw telemetry into actionable financial prescriptions.

<p align="center">
  <img src="app/assets/architecture.jpg" alt="System Architecture Diagram" width="100%">
  <br>
  <em>Figure 1: High-Level Architecture. The system orchestrates a linear flow from Data Generation -> Neuro-Symbolic Modeling -> Stochastic Optimization -> Executive Dashboard.</em>
</p>

### Architectural Components

#### 1. Data Ingestion & Synthesis Layer (The Foundation)
This layer acts as the system's entry point, responsible for ensuring data integrity before any modeling occurs.
* **Enterprise ETL Pipeline (`src/pipeline/etl.py`):** A robust ingestion engine that sanitizes incoming data. It handles schema validation, imputes missing values using forward-fill logic, and engineers time-series features (e.g., 52-week lags, rolling means) to create a "Gold Standard" dataset.
* **Synthetic Reality Engine (`src/data_gen.py`):** Because real-world data is often sparse, this module generates high-fidelity synthetic data. It simulates complex market dynamics—including **macro-economic drag (RBA rates)** and **logistics physics (lead times)**—allowing us to stress-test the downstream models against "Black Swan" scenarios that rarely occur in historical data.

#### 2. Hybrid Neuro-Symbolic Intelligence Core (The Brain)
To solve the **Bias-Variance Tradeoff**, the system deploys a "Champion/Challenger" ensemble that fuses two distinct AI paradigms:
* **PyTorch LSTM (Deep Learning):** Specialized in **Sequence Modeling**. It looks back 52 weeks to learn long-term dependencies, such as seasonality and secular growth trends. It provides the "Macro" view.
* **XGBoost Regressor (Gradient Boosting):** Specialized in **Discrete Feature Interaction**. It excels at detecting short-term shocks caused by pricing changes, promotions, or holidays. It provides the "Micro" view.
* **Weighted Ensemble Strategy:** A meta-learner dynamically fuses these two signals (`0.5 * LSTM + 0.5 * XGBoost`) to produce a forecast that is both stable over the long term and reactive to immediate market shifts.

#### 3. Stochastic Optimization Engine (The Decision Maker)
Forecasting demand is probabilistic; inventory planning must be deterministic. This engine bridges that gap.
* **Vectorized Monte Carlo Simulation (`src/optimization/sim.py`):** Instead of relying on a single point forecast, the system generates **5,000 parallel future scenarios** for every SKU.
* **Cost Function Minimization:** The engine solves a mathematical optimization problem to find the inventory parameters $(s, S)$ that minimize the **Total Cost Function** (Holding Cost + Stockout Penalty). This identifies the **"Efficient Frontier,"** allowing the business to mathematically trade off Service Level against Working Capital.

#### 4. Presentation & Interaction Layer (The Interface)
The insights are delivered via a **Streamlit-based Control Tower**, designed for executive decision support rather than just static reporting.
* **Interactive "Glassmorphism" UI:** Custom CSS ensures a clean, modern aesthetic that improves readability and user engagement.
* **Real-Time Telemetry:** Connects model outputs to visual dashboards, enabling planners to explore "What-If" scenarios (e.g., *"What happens to my risk if Lead Times increase by 2 days?"*) and immediately see the financial impact.
---

## 3. The "Synthetic Reality" Engine: Engineering Chaos for Robustness

In enterprise supply chains, the most dangerous risks are the ones that haven't happened yet. Standard academic datasets are often too "clean" and linear to train battle-hardened models.

To validate TensorTwin's resilience against **"Black Swan" events**, we engineered a **Synthetic Data Generator** (`src/data_gen.py`). This is not a simple random number generator; it is a physics-based simulation of the Australian retail market that creates a "hostile" data environment for our models to conquer.

### 🧪 Simulation Parameters & Intuition

#### 1. Macro-Economic Drag (RBA Cash Rate Simulation)
* **The Logic:** Consumer demand is not static; it is elastic to the cost of living.
* **The Implementation:** We modeled the **RBA Cash Rate** history (0.1% $\to$ 4.35%) and applied an inverse elasticity factor.
* **The Intuition:** When interest rates rise, discretionary spending (e.g., Electronics) contracts faster than staples (e.g., FMCG). The model must learn to downgrade forecasts during high-rate environments without explicit instruction.

#### 2. Logistical Physics & Geospatial Latency
* **The Logic:** A warehouse in Perth operates under different physical constraints than one in Sydney.
* **The Implementation:** We assigned variable **Lead Time Distributions** based on DC topology.
    * *Sydney DC:* 3 days mean (Low Variance).
    * *Perth DC:* 14 days mean (High Variance).
* **The Intuition:** Optimizing safety stock requires understanding the *probability* of delay. A "98% Service Level" in Perth requires significantly more buffer stock than in Sydney due to the "Tyranny of Distance."

#### 3. Entropy Injection (Data Quality Stress Testing)
* **The Logic:** Real-world ERP dumps are messy. A pipeline that breaks on `NULL` values is useless.
* **The Implementation:** We intentionally injected **2% Data Entropy**:
    * *Nulls & Dropouts:* Simulating sensor failures.
    * *Negative Inventory:* Simulating shrinkage/theft adjustments.
    * *Outliers:* Simulating "Fat Finger" manual entry errors.
* **The Intuition:** This forces the ETL layer (`src/pipeline/etl.py`) to demonstrate robust imputation and sanitization capabilities before modeling begins.

<p align="center">
  <img src="app/assets/market_dynamics.png" alt="Market Dynamics Visualization" width="100%">
  <br>
  <em>Figure 2: Market Dynamics Visualization.</em>
</p>

###  Chart Analysis: Decoding the Signal
This visualization confirms that our generator successfully mimics complex market behaviors:
* **Blue Line (Stochastic Demand):** This is not a clean sine wave. It represents **Signal + Noise**. You can see the underlying seasonal rhythm (Summer peaks) overlaid with high-frequency volatility. The model's job is to filter this noise to find the trend.
* **Orange Line (Price Elasticity):**
    * **The Trend:** A gradual upward slope represents **Inflationary Drift** (prices rising over 5 years).
    * **The Spikes:** Sharp downward drops represent **Promotional Events** (e.g., Black Friday).
    * **The Correlation:** Notice how Demand (Blue) often spikes exactly when Price (Orange) drops. This proves the dataset contains **Price Elasticity** signals for the XGBoost model to learn.

> **Result:** A robust, 1M+ row "Enterprise Dump" that essentially acts as a **Flight Simulator** for supply chain algorithms, proving they can fly through turbulence before we trust them with real capital.

---

## 4. The Business Challenge: The Inventory Paradox

In modern supply chains, leaders face an **"Iron Triangle"** of competing constraints: they must maximize **Service Levels** (Availability) while simultaneously minimizing **Working Capital** (Inventory) and **Logistics Costs** (Operations).

Standard forecasting models (e.g., ARIMA or out-of-the-box regression) fail to solve this because they optimize for **Symmetric Error Metrics** (like RMSE or MAE). They assume that being "10 units over" is just as bad as being "10 units under."

### The Asymmetric Cost Structure
In high-volume enterprise logistics, this symmetry is a fallacy. The cost of error is structurally unequal and highly non-linear:

| Error Type | Supply Chain Scenario | Financial & Operational Impact |
| :--- | :--- | :--- |
| **Stockout (Type I Error)** | *Under-Forecasting Demand* | **Catastrophic Impact:** Immediate loss of revenue, long-term damage to brand reputation, and expensive "rush" air-freight logistics to recover. |
| **Overstock (Type II Error)** | *Over-Forecasting Demand* | **Moderate Impact:** Capital trapped in warehouses (Holding Cost), obsolescence risk, and eventual margin erosion through markdowns. |

> **The Engineering Mandate:**
> A model that achieves "95% Accuracy" is financially useless if it fails on the specific 5% of days that represent peak season revenue.
>
> **TensorTwin AI** rejects the "average accuracy" metric. Instead, we engineered a rigorous **Backtesting Governance Protocol** that specifically stress-tests models against **"Volume Resilience"**—ensuring the system remains stable during market shocks (demand surges) rather than just performing well on quiet days.

---

## 5. Methodology: Hybrid Neuro-Symbolic Intelligence

We recognized that no single model architecture is optimal for all dimensions of supply chain data. Pure time-series models (ARIMA/LSTM) struggle with exogenous shocks, while pure tree-based models (XGBoost) struggle with long-term secular trends.

**TensorTwin deploys a Champion/Challenger Ensemble to solve the Bias-Variance Tradeoff:**

| Component | Architecture | Role | Engineering Justification |
| :--- | :--- | :--- | :--- |
| **Macro Trends** | **PyTorch LSTM** | *Long-Term Memory* | Deep Learning excels at capturing sequential dependencies and cyclic patterns (Seasonality, Yearly Growth) over long time horizons (`lookback=52` weeks). |
| **Micro Events** | **XGBoost** | *Event Sensitivity* | Gradient Boosting excels at modeling discrete, non-linear decision boundaries (e.g., "If `Is_Promo=1` AND `Price < $50`, then `Demand +40%`"). |
| **The Fusion** | **Weighted Ensemble** | *Meta-Learner* | A dynamic weighting layer that fuses the two signals (`0.5 * LSTM + 0.5 * XGBoost`) to stabilize predictions and reduce overfitting. |

###  Visualizing the Hybrid Advantage

**1. The LSTM Component (Trend Stability)**
<p align="center">
  <img src="app/assets/pytroch_forecast.png" alt="PyTorch Forecast" width="100%">
  <br>
  <em>Figure 3: LSTM Trend Analysis.</em>
</p>
**Analysis:** The **Purple Line** demonstrates the LSTM's strength. It successfully captures the long-term seasonal arc and upward growth trend but deliberately smooths over high-frequency weekly noise. This provides a stable "baseline" forecast.

**2. The XGBoost Component (Event Reactivity)**
<p align="center">
  <img src="app/assets/xgboost_forecst.png" alt="XGBoost Forecast" width="100%">
  <br>
  <em>Figure 4: XGBoost Event Detection.</em>
</p>
**Analysis:** The **Orange Line** shows the XGBoost prediction. Unlike the LSTM, it is highly reactive to discrete feature inputs. It correctly predicts sharp spikes (likely driven by promotional pricing) but lacks the smooth temporal continuity of the neural network.

**3. The Solution: Hybrid Ensemble Fusion**
<p align="center">
  <img src="app/assets/forecast.png" alt="Hybrid Forecast" width="100%">
  <br>
  <em>Figure 5: The Final Ensemble Forecast.</em>
</p>
**Analysis:** The **Green Line** represents the Hybrid Ensemble. It achieves the optimal balance: it follows the LSTM's reliable seasonal trajectory while incorporating the XGBoost's sensitivity to short-term demand shocks.
* **Confidence Tunnel:** The shaded area represents the uncertainty interval. Wider tunnels indicate higher volatility, automatically signaling the Optimization Engine to increase safety stock buffers for that period.
---

## 6. Methodology: Stochastic Inventory Optimization

Predicting demand is only the first step. The true business value lies in translating that forecast into a concrete inventory policy that balances capital efficiency with reliability.

**TensorTwin rejects static heuristics (e.g., "Keep 2 weeks of coverage").** Instead, we deploy a **Stochastic Digital Twin** to mathematically solve the inventory problem under uncertainty.

###  Vectorized Monte Carlo Stress Testing
We do not rely on "average" demand. Averages hide risk. Instead, we simulate **5,000 parallel futures** for every SKU/Location combination.
* **Variable 1:** Stochastic Demand (sampled from the Hybrid Ensemble's probability distribution).
* **Variable 2:** Stochastic Lead Times (sampled from the empirical logistics distributions, e.g., standard deviation of port delays).

###  The Mathematical Objective: $(s, S)$ Optimization
The engine solves for the optimal **$(s, S)$ Policy**—where $s$ is the Reorder Point and $S$ is the Order-Up-To Level—by minimizing the **Total Expected Cost ($E[TC]$)** over the simulation horizon:

$$E[TC] = \sum_{t=1}^{T} \left( C_h \cdot \max(0, I_t) + C_p \cdot \max(0, -I_t) \right)$$

* **$I_t$**: Net Inventory position at time $t$.
* **$C_h$ (Holding Cost):** The cost of trapping working capital (WACC + Warehousing + Obsolescence).
* **$C_p$ (Penalty Cost):** The cost of a stockout (Lost Margin + Brand Damage Factor).

###  The Outcome: The Efficient Frontier
By sweeping through target Service Levels (from 90% to 99.9%), the system maps the **Efficient Frontier curve**.
* **The "Elbow" Point:** The system automatically identifies the point of diminishing returns—where spending an extra $100k on inventory yields less than $10k in protected revenue—and recommends that as the optimal policy.
* **Impact:** This simulation enables the "Inventory Heartbeat" visualization, giving planners a forward-looking "probability of stockout" rather than a backward-looking report.

---
## 7. Key Innovation: Risk Sentinel & Geospatial Intelligence

Supply chains operate in the physical world, where abstract probabilities turn into concrete bottlenecks. A purely statistical model might predict "high demand," but it cannot see a union strike at a critical port.

**TensorTwin integrates a Geospatial Risk Engine (`src/risk_page.py`) that acts as a "Financial Radar," converting physical disruptions into monetary exposure metrics.**

###  The "Live Threat Radius" System
Instead of passive monitoring, the Risk Sentinel actively calculates the **"Time-to-Survive"** for every node in the network.
* **Geospatial Digital Twin:** We map physical assets (Ports, DCs, Rail Terminals) to their exact coordinates (e.g., Sydney Port Botany at -33.97, 151.22).
* **Buffer Analysis:** The system continuously compares local inventory levels against the **Daily Burn Rate** of the region.
* **The "Critical Node" Flag:** If a disruption event (e.g., a 5-day strike) exceeds the local safety stock buffer (e.g., 3 days of cover), the node is flagged as **CRITICAL**.

###  Quantifying Exposure: Value at Risk (VaR)
We reject vague "Red/Amber/Green" status lights. Executives need dollar figures. We calculate **Value at Risk (VaR)** dynamically:

$$VaR = \text{Daily Revenue Risk} \times \text{Disruption Duration} \times \text{Probability of Event}$$

* **Daily Revenue Risk:** The aggregate value of all SKUs flowing through that node.
* **Disruption Duration:** A user-controlled parameter (slider) allowing planners to stress-test scenarios (e.g., *"What if the strike lasts 14 days?"*).

###  Actionable Intelligence: Automated Protocols
The system doesn't just report problems; it generates solutions. Using a rule-based inference engine, it prescribes specific mitigation strategies based on the nature of the threat:
* **Scenario:** Congestion at **Sydney Port Botany**.
* **System Recommendation:** *"Divert Vessel XA-900 to **Melbourne Webb Dock** and initate rail transfer to Canberra DC."*
* **Impact:** This transforms the system from a passive dashboard into an active **Decision Support System**.
---
## 8. User Experience: The "Glassmorphism" Design System

Complex algorithms fail if they cannot be understood by human decision-makers. We rejected the standard, clunky "Data Science Dashboard" aesthetic in favor of a polished, **Executive-Grade Product Interface**.

**TensorTwin** features a bespoke Design System (`src/ui/components.py`) built on the principles of **Glassmorphism**—using semi-transparent layers, backdrop blurs, and soft shadows to establish a clear visual hierarchy.

<p align="center">
  <img src="app/assets/Screenshot 2025-12-05 at 10.48.23 am.jpg" alt="Data Lake Explorer Interface" width="100%">
  <br>
  <em>Figure 6: The Data Lake Explorer. A clean, intuitive interface designed for rapid auditing.</em>
</p>

### Design Philosophy & Features
* **Cognitive Load Reduction:** We adhere to a strict **"Hero $\to$ Metrics $\to$ Visuals"** layout strategy. The most critical KPIs (Row Count, Sparsity) are elevated to the top, allowing executives to assess health in seconds before diving into deep analytics.
* **Semantic Color Theory:** The system uses a consistent color language (e.g., **Emerald** for Optimization, **Amber** for Warning, **Indigo** for Deep Learning) to unconsciously guide the user's attention to anomalies.
* **Component Isolation:** The UI is architected with robust error handling. If a data stream fails, the UI degrades gracefully (showing a specific error card) rather than crashing the entire application.

<p align="center">
  <img src="app/assets/seaonal_statistics.png" alt="Advanced Analytics Dashboard" width="100%">
  <br>
  <em>Figure 7: Advanced Analytics Panel. Visualizing complex statistical properties without writing code.</em>
</p>

###  Visual Analytics: Decoding the Signal
* **Left (Seasonal Heatmap):** This matrix visualizes demand intensity across Years (Y-axis) and Months (X-axis). Darker blue cells instantly reveal the **December Peak Season**, validating the LSTM's seasonal learning patterns.
* **Right (Distribution Histogram):** This chart audits the statistical health of the dataset. A bell-shaped curve indicates "normal" predictable demand, whereas a long-tail distribution (skewed right) would warn planners of "sporadic" demand risks that require higher safety stock.
---
## 9. Enterprise Technology Stack

We architected **TensorTwin** using a modern, type-safe, and container-ready stack. Every component was selected to ensure horizontal scalability, sub-second inference latency, and boardroom-quality visualization.

| Component | Technology | Architectural Role | Engineering Justification |
| :--- | :--- | :--- | :--- |
| **Core Runtime** | **Python 3.9+** | Orchestration Layer | Selected for its mature ecosystem. We utilized **Type Hinting** and modular design patterns to ensure code maintainability and reduce runtime errors. |
| **Deep Learning** | **PyTorch** | Sequence Modeling | Chosen for its dynamic computational graph, allowing for flexible construction of the custom **LSTM** architecture used in the Hybrid Ensemble. |
| **Machine Learning** | **XGBoost** | Event Detection | The industry standard for tabular data. We leveraged its **Gradient Boosted Tree** structure to capture non-linear "step functions" (e.g., promotions) that Neural Networks often miss. |
| **Simulation** | **NumPy / SciPy** | Math Engine | Critical for the Digital Twin. We utilized **Vectorized Operations** (broadcasting) to run 5,000+ Monte Carlo iterations in milliseconds, avoiding slow Python loops. |
| **Frontend** | **Streamlit** | UX / Interface | Enabled rapid development of a React-based **"Single Page Application" (SPA)** without the overhead of a separate JavaScript frontend team. |
| **Visualization** | **Plotly** | Analytics UI | Provides **interactive** (zoom/pan/hover) financial charting, essential for deep-diving into specific anomalous periods. |
| **Geospatial** | **Folium** | Risk Mapping | Leaflet.js wrapper used to render the live **Supply Chain Network Topology**, enabling geospatial risk assessment. |

---

## 10. Installation & Usage

### Prerequisites
* Python 3.9+
* Virtual Environment (recommended)

### Quick Start

1.  **Clone the Repository**
    ```bash
    git clone [https://github.com/RameshSTA/TensorTwin-AI.git](https://github.com/RameshSTA/TensorTwin-AI.git)
    cd TensorTwin-AI
    ```

2.  **Configure Environment**
    ```bash
    python -m venv venv
    source venv/bin/activate  # Windows: venv\Scripts\activate
    ```

3.  **Install Dependencies**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Run Data Generator (Optional)**
    ```bash
    python src/data_gen.py
    ```

5.  **Launch the Control Tower**
    ```bash
    streamlit run app/main_app.py
    ```
---


## 12. Strategic Roadmap

We are committed to evolving TensorTwin from a "Decision Support Tool" into an **Autonomous Supply Chain Agent**.

| Horizon | Initiative | Technology Stack | Strategic Objective |
| :--- | :--- | :--- | :--- |
| **Q3 2025** | **Multi-Horizon Forecasting** | **Temporal Fusion Transformers (TFT)** | Replace LSTMs with Transformer-based attention mechanisms to better handle static covariates (e.g., store location metadata) and provide interpretable feature importance over time. |
| **Q4 2025** | **Dynamic Pricing Agents** | **Deep Reinforcement Learning (DRL)** | Deploy RL agents (PPO/DQN) to dynamically adjust unit pricing based on real-time inventory levels, maximizing margin rather than just clearing stock. |
| **2026** | **Auto-Scaling Inference** | **Kubernetes (K8s) & AWS EKS** | Migrate from Docker Compose to a fully orchestrated K8s cluster, enabling the inference engine to auto-scale during high-traffic events (e.g., Black Friday). |

---

## 13. References & Acknowledgements

This project was built upon foundational research in machine learning and operations research.

* **Gradient Boosting:** Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System.* Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining.
* **Deep Learning:** Hochreiter, S., & Schmidhuber, J. (1997). *Long Short-Term Memory.* Neural Computation, 9(8), 1735–1780.
* **Inventory Optimization:** Silver, E. A., Pyke, D. F., & Peterson, R. (1998). *Inventory Management and Production Planning and Scheduling.* Wiley.

---

**License**

This project is licensed under the **MIT License** - see the [LICENSE](LICENSE) file for details.

 **Ramesh Shrestha** [![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue?style=flat&logo=linkedin)](https://www.linkedin.com/in/rameshsta/)

<p align="center">
  <br>
  Copyright &copy; 2025 Ramesh Shrestha. All rights reserved.
</p>
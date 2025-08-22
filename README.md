
<div align="center">

# AI-Powered Autoscaling & Security Platform
**A proactive, intelligent system that forecasts application load, detects anomalies, and automates infrastructure scaling and security responses.**

</div>

<p align="center">
<img src="https://img.shields.io/badge/Python-3.9+-blue.svg" alt="Python Version">
<img src="https://img.shields.io/badge/Framework-FastAPI-green.svg" alt="FastAPI">
<img src="https://img.shields.io/badge/Frontend-React-blue.svg" alt="React">
<img src="https://img.shields.io/badge/Database-MongoDB-green.svg" alt="MongoDB">
<img src="https://img.shields.io/badge/License-MIT-lightgrey.svg" alt="License">
</p>

---

### **AI-Powered Autoscaling & Security Platform** is a full-stack, production-ready platform that revolutionizes traditional autoscaling methods. By leveraging an advanced two-stage machine learning model, it predicts future traffic patterns and provides real-time anomaly detection. This enables proactive infrastructure scaling while efficiently handling traffic surges and potential security threats.

---

<div align="center">

<!-- Placeholder for a GIF of the React Dashboard -->
<p align="center">A high-level glimpse of the AI-Powered Autoscaling & Security Platform dashboard, offering real-time insights and control.</p>
<img src="https://placehold.co/800x450/2d3748/e2e8f0?text=AI-Powered%20Autoscaling%20%26%20Security%20Platform%20Dashboard" alt="Platform Dashboard Preview">

</div>

---

### 📂 **Project Structure**

```bash
ai-powered-autoscaling-security-platform/
├── app/                 # FastAPI backend service
├── frontend/            # React frontend application
├── data/                # Datasets for model training (gitignored)
├── models/              # Saved ML models (gitignored)
├── scripts/             # CLI scripts for training and simulation
├── src/                 # Core Python source code for models and logic
├── LICENSE
└── README.md
```

---

### ✨ **Core Features**

| **Feature** | **Description** |
| ----------- | --------------- |
| **Predictive Autoscaling** | Utilizes a **Prophet + RandomForest** model to forecast user load up to two hours in advance, allowing for proactive infrastructure scaling and cost optimization. |
| **Intelligent Security** | An **Isolation Forest + LSTM** model analyzes high-frequency metrics to detect anomalies, identifying potential DDoS attacks and integrating with a threat intelligence feed. |
| **GenAI Configuration** | Automatically generates **Docker Compose** configurations using a generative AI model, translating scaling decisions into deployable infrastructure-as-code. |
| **Full-Stack Architecture** | A robust **FastAPI** backend, a persistent **MongoDB** database for historical data, and an interactive **React** frontend for monitoring and control. |

---

### 🛠️ **Technology Stack**

| **Category**   | **Technologies**                                  |
| -------------- | -------------------------------------------------- |
| **Frontend**   | `React`, `JavaScript`, `Plotly.js`, `TailwindCSS`  |
| **Backend**    | `Python`, `FastAPI`, `Pydantic`, `Uvicorn`         |
| **Database**   | `MongoDB`, `PyMongo`                               |
| **ML/AI**      | `Scikit-learn`, `Prophet`, `TensorFlow`, `Transformers` |
| **DevOps**     | `Docker`                                           |

---

### 🏗️ **System Architecture**

The diagram below illustrates the flow of data and interactions between the different components of the platform.

```
+-----------------+      +----------------------+      +-----------------+
|  React Frontend | <--> |   FastAPI Backend    | <--> |   MongoDB       |
| (Monitoring UI) |      | (API & ML Models)    |      | (Data Store)    |
+-----------------+      +----------------------+      +-----------------+
        |                        |                             |
        |                        v                             v
        |      +---------------------------------+     +---------------+
        |      |      Two-Stage ML Engine        |     | - Scaling Hist|
        |      |---------------------------------|     | - Metrics Logs|
        |      | 1. Primary Model (Forecasting)  |     +---------------+
        |      | 2. Secondary Model (Anomalies)  |
        |      +---------------------------------+
        |                        |
        |                        v
        |      +---------------------------------+
        |      |   GenAI Config Generator        |
        |      | (Docker Compose Creation)       |
        |      +---------------------------------+
        |                        |
        v                        v
+-----------------+      +----------------------+
|  User/Operator  |      |  Target Infrastructure |
+-----------------+      +----------------------+
```

---

### 🚀 **Getting Started**

Follow the steps below to set up and run the platform locally.

#### **Prerequisites**
- Python 3.9+
- Node.js and npm (for React frontend)
- MongoDB instance (local or cloud-based)
- Git

---

#### 1. **Backend Setup**
Clone the repository and set up the Python environment.

```bash
# Clone the repository
git clone <your-repository-url>
cd ai-powered-autoscaling-security-platform

# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate  # For Windows: .venv\Scriptsctivate

# Install the required Python packages
pip install -r requirements.txt
```

#### 2. **Prepare Data and Train Models**
Place your datasets (e.g., `yearly_synthetic_dataset_with_scaling.csv`) into the `data/` directory.

```bash
# Create the data directory
mkdir data

# Train the primary forecasting model
python scripts/train_primary.py --data data/yearly_synthetic_dataset_with_scaling.csv

# Train the secondary anomaly detection model
python scripts/train_secondary.py --data data/system-10_with_binned_instances.csv
```

#### 3. **Configure and Run the Backend**
Ensure your MongoDB connection string is configured (e.g., via an environment variable). Then, start the FastAPI server.

```bash
# Start the FastAPI application
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

The API will be accessible at [http://localhost:8000](http://localhost:8000).

#### 4. **Frontend Setup**
In a separate terminal, navigate to the frontend directory to set up and run the React application.

```bash
# Navigate to the frontend directory
cd frontend

# Install npm dependencies
npm install

# Start the React development server
npm start
```

The dashboard will be available at [http://localhost:3000](http://localhost:3000).

---

### 📄 **License**
This project is licensed under the MIT License. See the [LICENSE](./LICENSE) file for more details.

---

<div align="center">
Made with ❤️ by Your Name/Team
</div>

# K-Means Iris Streamlit Project

This project demonstrates **K-Means clustering from scratch** using NumPy and visualizes results with a Streamlit app.

## Features

- Uses the Iris dataset loaded from `sklearn.datasets`
- Implements K-Means manually in `models/kmeans.py` (no `sklearn.cluster.KMeans`)
- Organized project structure with `data`, `models`, and `utils` folders
- Interactive Streamlit dashboard for exploring cluster assignments and model settings

## Project Structure

```text
kmeans-iris-streamlit/
├── app.py
├── data/
│   └── load_data.py
├── models/
│   └── kmeans.py
├── utils/
│   └── preprocessing.py
├── requirements.txt
└── README.md
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run the Streamlit App

```bash
streamlit run app.py
```

Then open the local URL shown in your terminal (usually `http://localhost:8501`).

## How It Works

1. Load Iris data into a DataFrame.
2. Standardize numeric features.
3. Run custom K-Means:
   - random centroid initialization
   - assignment step via Euclidean distance
   - centroid update via cluster means
   - convergence check by centroid shift
4. Visualize cluster assignments and inertia in Streamlit.

## Notes

- This implementation is intended for educational purposes.
- Empty clusters are handled by keeping the previous centroid for that cluster.

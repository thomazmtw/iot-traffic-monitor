# Real-Time IoT Network Traffic Monitor and Intrusion Detection (RT-IoT2022)

DSA main project, Team 2.

## Team and contributions
| Member | Part | Notebook | Script |
|---|---|---|---|
| Arya | Cleaning, balancing, class weights | `notebooks/01_data_cleaning.ipynb` | `src/part1_data_cleaning.py` |
| Aiswarya Lekshmi | Feature audit, EDA, ETL and SQLite | `notebooks/02_eda_etl.ipynb` | `src/part2_eda_etl.py` |
| Sreejith J | 10-model benchmark and tuning | `notebooks/03_model_training.ipynb` | `src/part3_model_training.py` |
| Thomas Mathew | Streamlit web app | `notebooks/04_streamlit_app.ipynb` | `src/part4_app.py` |

## Run
1. `python -m pip install -r requirements.txt`
2. Save the dataset (UCI ID 942) as `data/raw/RT_IOT2022.csv`
3. `python src/part4_app.py --mode all`
4. `python -m streamlit run src/part4_app.py`

`data/` and `models/` are not tracked by Git. The `second_review/` folder holds the earlier milestone.

Dataset creators: B. S. Sharmila and Rohini Nagapadma (CC BY 4.0).

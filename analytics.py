import sqlite3
import pandas as pd
SQL = '''SELECT age, COUNT(*) AS encounters, SUM(readmitted_30) AS readmissions,
ROUND(100.0 * AVG(readmitted_30), 2) AS rate_pct
FROM encounters GROUP BY age ORDER BY CAST(SUBSTR(age, 2) AS INTEGER)'''

def age_summary(df):
    with sqlite3.connect(':memory:') as con:
        df[['age','readmitted_30']].to_sql('encounters',con,index=False)
        return pd.read_sql_query(SQL,con).to_dict('records')

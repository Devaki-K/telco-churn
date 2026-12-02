\# Dataset Source and Provenance



\## 1. Dataset Information



\- Dataset name: IBM Telco Customer Churn

\- Local filename: telco.csv

\- Local path: data/raw/telco.csv

\- File size: 970,457 bytes

\- Number of records: 7,043

\- Number of columns: 21

\- Format: CSV



\## 2. Source



\- Organization: IBM

\- Source repository: https://github.com/IBM/telco-customer-churn-on-icp4d

\- Reference download: https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/1fd6fd70906479be1712e64cfc0ea89f58466629/data/Telco-Customer-Churn.csv

\- Local acquisition method: To be confirmed.



\## 3. File Integrity



\- Hash algorithm: SHA-256

\- SHA-256: `16320C9C1EC72448DB59AA0A26A0B95401046BEF5D02FD3AEB906448E3055E91`



Recalculate using:



```powershell

Get-FileHash .\\data\\raw\\telco.csv -Algorithm SHA256

```



\## 4. Important Fields



| Role | Columns |

|---|---|

| Customer identifier | customerID |

| Potential numeric inputs | tenure, MonthlyCharges, TotalCharges |

| Potential categorical inputs | Contract, InternetService, PaymentMethod |

| Prediction target | Churn |



The Churn column contains Yes and No labels.



\## 5. Initial Observations



\- Total customers: 7,043

\- Churn = No: 5,174

\- Churn = Yes: 1,869

\- Churn proportion: approximately 26.54%



\## 6. Data Handling Policy



\- The original CSV is stored in `data/raw/`.

\- The original dataset must remain unchanged.

\- No cleaning, imputation, feature engineering, train/test splitting or model training is performed in TP01.

\- `customerID` is an identifier, not a predictive input.

\- `Churn` is the target, not a predictive input.


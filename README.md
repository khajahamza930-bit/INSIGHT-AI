# INSIGHT AI



An intelligent system for analysing data and performing machine learning.



Often when analysing data we require various tools to help with tasks such as data cleansing, plotting graphs and building and applying machine learning models.



I set out to develop an application which combines all of these so that people can analyse data – without needing to write code for each operation.



Python, FastAPI and React (amongst other tools) were used to develop this application.



What Can You Do?



Upload CSV and Excel files.

Browse data.



Plot graphs and obtain statistics relating to data.

Identify and deal with empty data values.

Delete duplicate entries.

Alter data type for columns.

Identify and process data ‘outliers’.

Build machine learning models (for classification and regression).

Assess performance of machine learning models (using a range of assessment criteria).

Compare machine learning models.

Make predictions.

Import and export (signed) machine learning model files.

Access and manage both data and machine learning models (via personal login details).



There is also a Windows version of Insight AI.

Technologies

Technology Use

——— ———————————————



Python Backend

FastAPI Develop APIs

React Frontend

Vite Frontend

Pandas, NumPy Data

Scikit-learn Machine learning

Recharts Plotting

SQLite Store data

Argon2 Encrypt passwords

Joblib Save machine learning models

pywebview Create Windows application

PyInstaller Package for Windows

Cloudflare R2 can be used (where desired) to store data in the ‘cloud’.

Running

If you wish to run Insight AI then:

1. Clone the code

```bash



git clone https://github.com/khajahamza930-bit/INSIGHT-AI.git

cd INSIGHT-AI

```

2. Set-up back-end

Set up a virtual environment:

```bash

python -m venv .venv

```

Activate this environment (in Windows Power Shell):

```powershell

.\.venv\Scripts\Activate.ps1

```

Install packages:

```bash

python -m pip install -r requirements.txt

```

Start the back-end:

```bash

python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000

```

The back-end will be available at:

http://127.0.0.1:8000

You can also access the API (to see details of the API) via:

http://127.0.0.1:8000/docs

3. Set-up front-end

In another terminal enter the command:

```bash

cd frontend

npm ci

npm run dev

```

Vite will display a URL – open this in a web browser.

Leave both terminals open whilst using Insight AI.

Windows

I have also produced a Windows version of Insight AI.

This automatically starts a local back-end – so there is no need for users to separately start both the back-end and front-end.

To run Insight AI (on Windows):

Unzip the Windows file.

Double click on the folder that was unzipped.

Click on INSIGHT-AI.exe to run the application.

Application data is saved to:

```text

%LOCALAPPDATA%\INSIGHT-AI\data

```

Note that this application uses a ‘folder based’ approach – so ensure that the .exe file remains with any associated files.

Testing

Back-end testing can be performed by entering the command:

```bash

python -m pytest tests -q

```

Front-end code can be tested by entering:

```bash

cd frontend

npm run lint

```

To generate a front-end version suitable for production use enter:

```bash

npm run build

```

End-to-end testing can be performed by entering:

```bash

npm run test:e2e

```

Deployment

Information on how to deploy Insight AI can be found in docs/DEPLOYMENT.md.

This provides details regarding how to configure the application, store data, implement user logins and enable secure HTTPS connections (amongst other deployment related details).

Structure

```text

INSIGHT-AI/

│

├── backend/

│ └── app/

│ ├── services/

│ ├── main.py

│ └── database.py

│

├── frontend/

│ ├── src/

│ └── package.json

│

├── desktop/

│ ├── launcher.py

│ ├── INSIGHT-AI.spec

│ └── INSIGHT-AI-release.spec

│

├── docs/

│ └── DEPLOYMENT.md

│

├── tests/

│

├── requirements.txt

└── README.md

```

About

Hello! My name is Hamza. I am currently studying B.Tech Computer Science & Engineering (specialising in Artificial Intelligence and Machine Learning).

Like to learn about, and develop, new software. Insight AI is one such development – allowing me to use a range of tools including Python, React, FastAPI, databases and machine learning.

Continually, I am developing my knowledge and abilities – largely through undertaking projects such as this.

GitHub: @khajahamza930-bit

Project: https://github.com/khajahamza930-bit/INSIGHT-AI

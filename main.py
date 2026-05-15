import pandas as pd
import tkinter as tk
from tkinter import ttk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt
from prophet import Prophet 
from statsmodels.tsa.holtwinters import ExponentialSmoothing
import numpy as np

root = tk.Tk()
root.title("Sales Forecast")

df = pd.read_excel("RuUpso.xlsx")
df = df.dropna()
df['Booking Date'] = pd.to_datetime(df['Booking Date'])
df['YearMonth'] = df['Booking Date'].dt.to_period('M')

budget_df = pd.read_excel("budgets.xlsx")
budget_df = budget_df.dropna()

elect_df = pd.read_excel("Electricity Charges, Upto 50 Units (1).xlsx", sheet_name="Data")
elect_df['YearMonth'] = pd.to_datetime(elect_df['period'])
el_result = elect_df.groupby(elect_df['YearMonth'].dt.to_period('M'))['electricity'].mean().reset_index()
el_result['YearMonth'] = el_result['YearMonth'].dt.to_timestamp()

energy_df = pd.read_csv("petrol.csv", encoding='latin')
energy_df['YearMonth'] = pd.to_datetime(energy_df['Period End'])
en_result = energy_df.groupby(energy_df['YearMonth'].dt.to_period('M'))['energy'].mean().reset_index()
en_result['YearMonth'] = en_result['YearMonth'].dt.to_timestamp()



#add manual shock function for 15 days(sold quantity zero), then predict next 6 months . then put an upper bound on yhat according to customer's budget(or include as a regressor value?).

#add remarks in a textbox like strike period: loss: compensation:       
#add some economic indicator (inflation, fuel prices, energy prices, labor pay) as a regressor (use a dataset of it, aggregate to monthly, use as a column corresponding to yearmonth)
#take energy dataset that is in downloads folder and include it as a regression variable (aggregate according to month and take average then associate with booked meters)

eid_ul_fitr = pd.DataFrame({
    'holiday': 'eid_ul_fitr',
    'ds': pd.to_datetime([
        '2023-04-21',  
        '2024-04-10',  
        '2025-03-30',   
        '2026-03-21',  
    ]),
    'lower_window': -10,
    'upper_window': 2,
})

eid_ul_adha = pd.DataFrame({
    'holiday': 'eid_ul_adha',
    'ds': pd.to_datetime([
        '2023-06-28',  
        '2024-06-17',  
        '2025-06-07',  
        '2026-05-27',  
    ]),
    'lower_window': 0,
    'upper_window': 2,
})

ashura = pd.DataFrame({
    'holiday': 'ashura',
    'ds': pd.to_datetime([
        '2023-07-29', 
        '2024-07-16', 
        '2025-07-05',  
        '2026-06-24',  
    ]),
    'lower_window': 0,
    'upper_window': 0,
})

pakistan_day = pd.DataFrame({
    'holiday': 'pakistan_day',
    'ds': pd.to_datetime([
        '2023-03-23',
        '2024-03-23',
        '2025-03-23',
        '2026-03-23',
    ]),
    'lower_window': 0,
    'upper_window': 0,
})

independence_day = pd.DataFrame({
    'holiday': 'independence_day',
    'ds': pd.to_datetime([
        '2023-08-14',
        '2024-08-14',
        '2025-08-14',
        '2026-08-14',
    ]),
    'lower_window': 0,
    'upper_window': 1,
})

iqbal_day = pd.DataFrame({
    'holiday': 'iqbal_day',
    'ds': pd.to_datetime([
        '2023-11-09',
        '2024-11-09',
        '2025-11-09',
        '2026-11-09',
    ]),
    'lower_window': 0,
    'upper_window': 1,
})

pakistan_holidays = pd.concat([
    eid_ul_fitr,
    eid_ul_adha,
    ashura,
    pakistan_day,
    independence_day,
    iqbal_day
]).reset_index(drop=True)


shock_start = pd.to_datetime("2026-04-01")
shock_end = pd.to_datetime("2026-04-20")

customer_name = tk.StringVar()

#initial customer selection
initial_customer = df['Customer'].iloc[0]

def update_plot(selected_customer):

    filtered_budget_df = budget_df[budget_df['Customer'] == selected_customer]
    filtered_df = df[df['Customer'] == selected_customer]

    monthly_sales = (
        filtered_df.groupby('YearMonth')['Booked Meters']
        .sum()
        .reset_index()
    )

    monthly_sales['YearMonth'] = monthly_sales['YearMonth'].dt.to_timestamp(how='start')

    monthly_sales = monthly_sales.merge(el_result, on='YearMonth', how='left')
    monthly_sales = monthly_sales.merge(en_result, on='YearMonth', how='left')

    prophet_df = (
        monthly_sales[['YearMonth', 'Booked Meters', 'electricity', 'energy']]
        .rename(columns={'YearMonth': 'ds', 'Booked Meters': 'y'})
        .sort_values('ds')
    )

    prophet_df["floor"] = 0

    n_points = len(prophet_df)
    print(f"number of points {n_points}")

    if n_points <= 5:
        print("Not enough datapoints")
        return

    if 6 <= n_points <= 18:
        print("using exp")

        model = ExponentialSmoothing(
            prophet_df['y'],
            trend='mul',
            seasonal=None
        )

        fit = model.fit()
        preds = np.clip(fit.forecast(6), 0, None)

        future_dates = pd.date_range(
            start=prophet_df['ds'].max() + pd.offsets.MonthBegin(1),
            periods=6,
            freq='MS'
        )

        forecast = pd.DataFrame({
            "ds": future_dates,
            "yhat": preds
        })

    else:
        print("using prophet")

        model = Prophet(
            growth="linear",
            yearly_seasonality=True,
            weekly_seasonality=False,
            daily_seasonality=False,
            holidays=pakistan_holidays
        )

        model.add_regressor("electricity")
        model.add_regressor("energy")

        prophet_df["electricity"] = prophet_df["electricity"].ffill().fillna(1)
        prophet_df["energy"] = prophet_df["energy"].ffill().fillna(1)

        model.fit(prophet_df)

        future = model.make_future_dataframe(periods=6, freq='MS')
        future["floor"] = 0

        future = future.merge(
            el_result.rename(columns={'YearMonth': 'ds'}),
            on='ds',
            how='left'
        ).merge(
            en_result.rename(columns={'YearMonth': 'ds'}),
            on='ds',
            how='left'
        )

     
        future["electricity"] = future["electricity"].ffill().fillna(
            prophet_df["electricity"].iloc[-1]
        )
        future["energy"] = future["energy"].ffill().fillna(
            prophet_df["energy"].iloc[-1]
        )

        forecast = model.predict(future)

    forecast['yhat'] = forecast['yhat'].clip(lower=0)

    forecast['month_start'] = forecast['ds']
    forecast['month_end'] = forecast['ds'] + pd.offsets.MonthEnd(1)

    shock_days_per_month = []

    for _, row in forecast.iterrows():
        start = max(row['month_start'], shock_start)
        end = min(row['month_end'], shock_end)

        if start <= end:
            shock_days = (end - start).days + 1
        else:
            shock_days = 0

        shock_days_per_month.append(shock_days)

    forecast['shock_days'] = shock_days_per_month

    backlog_next = 0
    backlog_next2 = 0
    adjusted_forecast = []
    loss_incur = 0

    for i, row in forecast.iterrows():

        yhat = row['yhat']
        shock_days = row['shock_days']

        
        days_in_month = (row['month_end'] - row['month_start']).days + 1
        per_day = yhat / days_in_month

        loss = per_day * shock_days

        adjusted = yhat - loss
        adjusted_forecast.append(adjusted)

        backlog_next = loss * 0.7
        backlog_next2 = loss * 0.3
        loss_incur += loss
        if i + 1 < len(forecast):
            forecast.at[i + 1, 'yhat'] += backlog_next
        if i + 2 < len(forecast):
            forecast.at[i + 2, 'yhat'] += backlog_next2

    forecast['yhat_adjusted'] = adjusted_forecast

    if filtered_budget_df.empty:
        budget = float('inf')
    else:
        budget = filtered_budget_df['Budget'].iloc[0]

    forecast['yhat_adjusted'] = forecast['yhat_adjusted'].clip(upper=budget)

    print("Forecasted quantities:")
    for ds, yhat in zip(forecast['ds'], forecast['yhat_adjusted']):
        print(f"{ds.strftime('%Y-%m')}: {yhat:.1f} units")

    ax.clear()

    ax.plot(forecast['ds'], forecast['yhat_adjusted'],
            color='red', label='Prediction')

    ax.plot(prophet_df['ds'], prophet_df['y'],
            color='black', label='Actual')

    ax.axhline(y=budget, color='green', linestyle='--', label='Budget')

    ax.set_title(f"Sales prediction for {selected_customer}")
    ax.set_xlabel("Month")
    ax.set_ylabel("Booked Meters")

    ax.legend()
    ax.grid()

    plt.setp(ax.get_xticklabels(), rotation=45)
    canvas.draw()

    textbox.delete("1.0", tk.END)
    comment = f"A strike happened at : {shock_start.strftime('%d/%m/%Y')}-{shock_end.strftime('%d/%m/%Y')}.\n Loss incurred : {loss_incur:.1f}. \n Customer budget limit: {budget:.1f}"
    textbox.insert(tk.END, comment)

def on_select(event):
    selected_customer = customer_name.get()
    update_plot(selected_customer)


fig, ax = plt.subplots(figsize=(7,6))
canvas = FigureCanvasTkAgg(fig, master=root)
canvas.get_tk_widget().grid(row=0, column=0, padx=10, pady=10)

combobox = ttk.Combobox(
    root,
    textvariable=customer_name,
    values=sorted(df['Customer'].unique()),
    state="readonly"
)
combobox.grid(row=1, column=0, padx=10, pady=10)
combobox.bind("<<ComboboxSelected>>", on_select)

textbox = tk.Text(root, height=35, width=35)
textbox.grid(row=0, column=1, rowspan=2, padx=10, pady=10)


root.grid_columnconfigure(0, weight=1)
root.grid_columnconfigure(1, weight=1)
root.grid_rowconfigure(0, weight=1)

update_plot(initial_customer)
root.mainloop()
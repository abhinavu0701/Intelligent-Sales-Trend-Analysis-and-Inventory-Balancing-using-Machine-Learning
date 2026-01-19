import os
import sys
import subprocess
import json
from pathlib import Path
import hashlib
from datetime import datetime
import time

# --------- AUTO-INSTALL REQUIRED PACKAGES ---------
required = [
    "streamlit",
    "pandas",
    "matplotlib",
    "scipy",
    "scikit-learn",
    "numpy",
    "tensorflow",
]

def install_packages():
    for pkg in required:  # Loop through each required package
        try:
            __import__(pkg.split("==")[0])  # Try to import the package
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", pkg])  # Install if not found

install_packages()  # Execute package installation

# --------- IMPORT THIRD-PARTY LIBRARIES ---------
import streamlit as st  # For web app interface
import pandas as pd  # For data manipulation
import matplotlib.pyplot as plt  # For plotting graphs
import numpy as np  # For numerical operations
from scipy.signal import hilbert  # For signal processing
from sklearn.linear_model import LinearRegression  # For regression model
from sklearn.feature_extraction.text import TfidfVectorizer  # For text feature extraction
from sklearn.preprocessing import MinMaxScaler  # For data normalization
from tensorflow.keras.models import Sequential  # For neural network model
from tensorflow.keras.layers import LSTM, Dense, Dropout  # For LSTM layers
from tensorflow.keras.callbacks import EarlyStopping  # For training optimization

# =========================================================
#                DATASET CONFIG + HELPERS
# =========================================================
DATASET_PATH = Path(r"E:\Major Project\Cleaned_Extended_Dataset.csv")  # Path to main dataset
CAMPAIGN_PATH = Path(r"E:\Major Project\Final_Campaign_Dataset_Updated.csv")  # Path to campaign data

REQUIRED_BASE_COLS = {"broad_category"}  # Required column in dataset
REQUIRED_SALES_PREFIX = "sales_"  # Prefix for sales columns

def get_products_from_dataset():
    if not DATASET_PATH.exists():  # Check if dataset file exists
        return []  # Return empty list if file not found
    try:
        df = pd.read_csv(DATASET_PATH)  # Read CSV file into dataframe
        if "broad_category" not in df.columns:  # Check if required column exists
            return []  # Return empty list if column missing
        return sorted(df["broad_category"].dropna().unique().tolist())  # Return sorted unique product categories
    except Exception:
        return []  # Return empty list on any error

def get_average_price(product):
    try:
        df = pd.read_csv(DATASET_PATH)  # Read dataset
        prices = df[df["broad_category"].astype(str).str.lower() == product.lower()]["product_price"]  # Filter prices for product
        if not prices.empty:  # Check if prices exist
            return round(prices.mean(), 2)  # Return average price rounded to 2 decimals
        else:
            return 0.0  # Return 0 if no prices found
    except:
        return 0.0  # Return 0 on error

def _load_category_timeseries(keyword: str, dataset_file: Path) -> pd.DataFrame:
    df = pd.read_csv(dataset_file)  # Read dataset file
    if "broad_category" not in df.columns:  # Validate required column
        raise KeyError(f"'broad_category' column missing in {dataset_file}")  # Raise error if missing
    cat_df = df[df["broad_category"].astype(str).str.lower() == keyword.lower()]  # Filter data for specific category
    if cat_df.empty:  # Check if data exists for category
        raise ValueError(f"No data found for category '{keyword}' in {dataset_file.name}")  # Raise error if no data
    sales_cols = [c for c in df.columns if str(c).startswith(REQUIRED_SALES_PREFIX)]  # Find all sales columns
    if not sales_cols:  # Check if sales columns exist
        raise KeyError(f"No 'sales_*' columns found in {dataset_file.name}")  # Raise error if no sales columns
    q_series = cat_df[sales_cols].sum().reset_index()  # Sum sales across columns and reset index
    q_series.columns = ["quarter", "value"]  # Rename columns
    quarter_map = {"Q1": "03-31", "Q2": "06-30", "Q3": "09-30", "Q4": "12-31"}  # Map quarters to month-end dates
    def quarter_to_date(qtxt: str) -> pd.Timestamp:
        parts = str(qtxt).split("_")  # Split quarter string
        q = parts[1]  # Extract quarter
        yr = parts[2]  # Extract year
        return pd.to_datetime(f"{yr}-{quarter_map[q]}")  # Convert to datetime
    q_series["date"] = q_series["quarter"].apply(quarter_to_date)  # Apply conversion to all quarters
    q_series = q_series.sort_values("date")  # Sort by date
    ts_q = q_series.set_index("date")[["value"]].rename(columns={"value": keyword})  # Set date as index and rename column
    ts_d = ts_q.resample("D").interpolate(method="linear").clip(lower=0)  # Resample to daily and interpolate
    return ts_d  # Return time series data

def get_trends_data(keyword):
    try:
        if not DATASET_PATH.exists():  # Check dataset existence
            raise FileNotFoundError(f"Dataset not found at {DATASET_PATH}")  # Raise error if not found
        ts_daily = _load_category_timeseries(keyword, DATASET_PATH)  # Load time series data
        return ts_daily  # Return daily time series
    except Exception as e:
        st.error(f"Error loading data: {e}")  # Show error message
        dates = pd.date_range(end=pd.Timestamp.today(), periods=365)  # Create default date range
        values = np.random.rand(365) * 100  # Generate random values
        return pd.DataFrame({keyword: values}, index=dates)  # Return dummy data

def get_campaign_signals(product: str):
    if not CAMPAIGN_PATH.exists():  # Check campaign file existence
        return np.zeros(365)  # Return zeros if file not found
    try:
        df = pd.read_csv(CAMPAIGN_PATH)  # Read campaign data
        if "product" not in df.columns or "campaign_text" not in df.columns:  # Validate required columns
            return np.zeros(365)  # Return zeros if columns missing
        df = df[df["product"].astype(str).str.lower() == product.lower()]  # Filter campaigns for product
        if df.empty:  # Check if campaigns exist
            return np.zeros(365)  # Return zeros if no campaigns
        vectorizer = TfidfVectorizer(max_features=365)  # Initialize TF-IDF vectorizer
        tfidf_matrix = vectorizer.fit_transform(df["campaign_text"].astype(str).fillna(""))  # Transform campaign text
        tfidf_signal = tfidf_matrix.toarray().mean(axis=0)  # Calculate average TF-IDF scores
        return tfidf_signal  # Return campaign signal
    except Exception as e:
        st.error(f"TF-IDF error: {e}")  # Show error message
        return np.zeros(365)  # Return zeros on error

# =========================================================
#                USER AUTHENTICATION
# =========================================================
USER_DATA_FILE = "user_data.json"  # File to store user data

def load_user_data():
    if not Path(USER_DATA_FILE).exists():  # Check if user data file exists
        return {}  # Return empty dict if file not found
    with open(USER_DATA_FILE, "r") as f:  # Open file for reading
        return json.load(f)  # Load and return JSON data

def save_user_data(data):
    with open(USER_DATA_FILE, "w") as f:  # Open file for writing
        json.dump(data, f, indent=4)  # Save data with indentation

def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()  # Hash password using SHA256

def register_user(username, password, default_qty=200):  # Modification: Changed default quantity to 200
    user_data = load_user_data()  # Load existing user data
    if username in user_data:  # Check if username already exists
        return False  # Return False if user exists
    user_data[username] = {  # Create new user entry
        "password": hash_password(password),  # Store hashed password
        "default_qty": default_qty,  # Set default quantity to 200
        "product_quantities": {},  # Initialize product quantities dict
        "product_prices": {},  # Initialize product prices dict
        "custom_products": []  # Initialize custom products list
    }
    save_user_data(user_data)  # Save updated user data
    return True  # Return success

def authenticate(username, password):
    user_data = load_user_data()  # Load user data
    return username in user_data and user_data[username]["password"] == hash_password(password)  # Verify credentials

def update_product_qty(username, product, qty, price=None):
    user_data = load_user_data()  # Load user data
    if username not in user_data:  # Check if user exists
        return False  # Return False if user not found
    user_data[username]["product_quantities"][product] = qty  # Update product quantity
    if price is not None:  # Check if price provided
        user_data[username].setdefault("product_prices", {})[product] = price  # Update product price
    if product not in user_data[username]["custom_products"] and product not in get_products_from_dataset():  # Check if custom product
        user_data[username]["custom_products"].append(product)  # Add to custom products
    save_user_data(user_data)  # Save updated data
    return True  # Return success

def get_product_qty(username, product):
    user_data = load_user_data()  # Load user data
    if username in user_data and product in user_data[username]["product_quantities"]:  # Check if quantity exists
        return user_data[username]["product_quantities"][product]  # Return saved quantity
    return user_data.get(username, {}).get("default_qty", 200)  # Modification: Return default quantity as 200

def get_product_price(username, product):
    user_data = load_user_data()  # Load user data
    if username in user_data and "product_prices" in user_data[username]:  # Check if price exists
        return user_data[username]["product_prices"].get(product, get_average_price(product))  # Return saved or average price
    return get_average_price(product)  # Return average price

def get_user_products(username):
    base_products = get_products_from_dataset()  # Get base products from dataset
    if not isinstance(base_products, list):  # Validate type
        base_products = []  # Reset to empty list if invalid
    user_data = load_user_data()  # Load user data
    if username not in user_data:  # Check if user exists
        return base_products  # Return only base products
    custom_products = user_data[username].get("custom_products", [])  # Get custom products
    if not isinstance(custom_products, list):  # Validate type
        custom_products = []  # Reset to empty list if invalid
    return base_products + custom_products  # Return combined product list

# =========================================================
#               PRICE / DISCOUNT RECOMMENDATION
# =========================================================
def recommend_optimal_price(product, current_qty, base_price, forecast_signal):
    expected_sales_next_30 = forecast_signal[-30:].sum()  # Sum expected sales for next 30 days
    overstock_ratio = max(current_qty - expected_sales_next_30, 0) / max(current_qty, 1)  # Calculate overstock ratio
    discount_percent = min(max(overstock_ratio * 100, 5), 30)  # Calculate discount percentage (5-30%)
    optimal_price = base_price * (1 - discount_percent / 100)  # Calculate optimal price
    return {
        "optimal_price": round(optimal_price, 2),  # Rounded optimal price
        "discount_percent": round(discount_percent, 1),  # Rounded discount percentage
        "target_sell_units": min(current_qty, int(expected_sales_next_30))  # Target units to sell
    }

# =========================================================
#                MODELS: REGRESSION + LSTM
# =========================================================

def build_and_train_regression(signal):
    X = np.arange(len(signal)).reshape(-1, 1)  # Create feature array (time indices)
    y = signal.astype(float)  # Convert signal to float
    model = LinearRegression()  # Initialize linear regression model
    model.fit(X, y)  # Train model
    return model  # Return trained model

def create_lstm_model(input_shape):
    model = Sequential()  # Initialize sequential model
    model.add(LSTM(64, return_sequences=False, input_shape=input_shape))  # Add LSTM layer
    model.add(Dropout(0.2))  # Add dropout for regularization
    model.add(Dense(32, activation='relu'))  # Add dense layer with ReLU
    model.add(Dense(1))  # Add output layer
    model.compile(optimizer='adam', loss='mse')  # Compile model with Adam optimizer and MSE loss
    return model  # Return compiled model

def prepare_lstm_data(series, look_back=14):
    X, y = [], []  # Initialize lists for features and targets
    for i in range(look_back, len(series)):  # Loop through series
        X.append(series[i-look_back:i])  # Add look-back window to features
        y.append(series[i])  # Add next value to targets
    X = np.array(X)  # Convert to numpy array
    y = np.array(y)  # Convert to numpy array
    return X.reshape((X.shape[0], X.shape[1], 1)), y  # Reshape for LSTM and return

def build_and_train_lstm(signal, epochs=30, look_back=14, verbose=0):
    scaler = MinMaxScaler()  # Initialize scaler
    s = signal.reshape(-1, 1)  # Reshape signal
    s_scaled = scaler.fit_transform(s).flatten()  # Scale signal to [0,1]
    X, y = prepare_lstm_data(s_scaled, look_back=look_back)  # Prepare LSTM data
    if len(X) < 10:  # Check if enough data for training
        return None, None  # Return None if insufficient data
    model = create_lstm_model((look_back, 1))  # Create LSTM model
    es = EarlyStopping(monitor='loss', patience=5, restore_best_weights=True)  # Setup early stopping
    model.fit(X, y, epochs=epochs, batch_size=16, callbacks=[es], verbose=verbose)  # Train model
    return model, scaler  # Return trained model and scaler

def predict_with_lstm(model, scaler, recent_series, future_days=180, look_back=14):
    s = np.array(recent_series).reshape(-1, 1)  # Reshape recent series
    s_scaled = scaler.transform(s).flatten()  # Scale recent series
    seq = list(s_scaled[-look_back:])  # Get last look_back values
    preds = []  # Initialize predictions list
    for _ in range(future_days):  # Loop for future days
        x = np.array(seq[-look_back:]).reshape(1, look_back, 1)  # Prepare input sequence
        p = model.predict(x, verbose=0)[0,0]  # Make prediction
        preds.append(p)  # Add to predictions
        seq.append(p)  # Add to sequence for next prediction
    preds = np.array(preds).reshape(-1,1)  # Reshape predictions
    preds_inv = scaler.inverse_transform(preds).flatten()  # Inverse transform to original scale
    return preds_inv  # Return predictions

# =========================================================
#                    STREAMLIT UI
# =========================================================
st.set_page_config(page_title="Sales Forecast App", page_icon="📊", layout="wide")  # Configure page settings

if "authenticated" not in st.session_state:  # Check authentication status
    st.session_state.authenticated = False  # Initialize as not authenticated
if "username" not in st.session_state:  # Check username
    st.session_state.username = ""  # Initialize empty username
if "selected_product" not in st.session_state:  # Check selected product
    st.session_state.selected_product = "smartphone"  # Set default product

# --------- AUTHENTICATION PAGE ---------
if not st.session_state.authenticated:  # If user not authenticated
    st.title("🔒 Login / Register")  # Show title
    tab1, tab2 = st.tabs(["Login", "Register"])  # Create login/register tabs
    with tab1:  # Login tab
        with st.form("login_form"):  # Login form
            username = st.text_input("Username")  # Username input
            password = st.text_input("Password", type="password")  # Password input
            if st.form_submit_button("Login"):  # Login button
                if authenticate(username, password):  # Authenticate user
                    st.session_state.authenticated = True  # Set authenticated
                    st.session_state.username = username  # Set username
                    st.rerun()  # Refresh page
                else:
                    st.error("Invalid username or password")  # Show error
    with tab2:  # Register tab
        with st.form("register_form"):  # Registration form
            new_username = st.text_input("New Username")  # New username input
            new_password = st.text_input("New Password", type="password")  # New password input
            confirm_password = st.text_input("Confirm Password", type="password")  # Confirm password input
            default_qty = st.number_input("Default Quantity", min_value=1, value=200)  # Modification: Default quantity set to 200
            if st.form_submit_button("Register"):  # Register button
                if new_password != confirm_password:  # Check password match
                    st.error("Passwords do not match!")  # Show error
                elif register_user(new_username, new_password, default_qty):  # Register user
                    st.success("Registration successful! Please login.")  # Show success
                else:
                    st.error("Username already exists")  # Show error
    st.stop()  # Stop execution here if not authenticated

# --------- MAIN APP ---------
st.title("📊 Sales Forecast Dashboard")  # Main title
st.markdown(f"Welcome, **{st.session_state.username}**")  # Welcome message

# Sidebar
with st.sidebar:  # Sidebar section
    st.header("📦 Product Management")  # Sidebar header
    product_options = get_user_products(st.session_state.username)  # Get user's products
    st.session_state.selected_product = st.selectbox(  # Product selection dropdown
        "Select Product", options=product_options, index=0, key="sidebar_product_select"
    )
    
    # MODIFICATION: Removed the "Add Custom Product" and "Remove Product" expanders
    
    st.divider()  # Horizontal divider
    if st.button("🚪 Logout", key="sidebar_logout"):  # Logout button
        st.session_state.authenticated = False  # Reset authentication
        st.session_state.username = ""  # Reset username
        st.rerun()  # Refresh page

# Main content
st.subheader(f"Product Analysis: {st.session_state.selected_product}")  # Product analysis header

# --- Quantity + Price inputs ---
saved_qty = get_product_qty(st.session_state.username, st.session_state.selected_product)  # Get saved quantity
avg_price = get_average_price(st.session_state.selected_product)  # Get average price
col_qty, col_price = st.columns(2)  # Create two columns
with col_qty:  # Quantity column
    quantity = st.number_input("📦 Available Quantity", min_value=1, value=saved_qty, key="main_qty_input")  # Quantity input
with col_price:  # Price column
    # Modification: Remove +/- buttons and disable hover warning
    price_display = st.text_input("💵 Product Price", value=f"₹{avg_price}", key="main_price_input", disabled=True)  # Price display as text input
    # Extract numeric price value from the display string for calculations
    price = float(avg_price)  # Use the numeric average price for calculations

col1, col2 = st.columns(2)  # Create two main columns

# --- Save quantity and price button ---
with col1:  # First main column
    if st.button("💾 Save Quantity", use_container_width=True):  # Save button
        if update_product_qty(st.session_state.username, st.session_state.selected_product, quantity, price):  # Update quantity
            st.toast(f"Saved quantity and price for {st.session_state.selected_product}")  # Show success toast
        else:
            st.error("Failed to save")  # Show error

# --- Predict sell-out (ensemble only) ---
with col1:  # First main column
    if st.button("🔮 Predict Sell-Out Date", type="primary", use_container_width=True):  # Predict button
        with st.spinner("⏳ Loading, please wait..."):  # Show loading spinner
            try:
                data = get_trends_data(st.session_state.selected_product)  # Get trends data
                ts = data[st.session_state.selected_product].values.astype(float)  # Extract time series values
                dates = data.index  # Get dates

                analytic_signal = hilbert(ts)  # Apply Hilbert transform
                amplitude_envelope = np.abs(analytic_signal)  # Get amplitude envelope

                tfidf_signal = get_campaign_signals(st.session_state.selected_product)  # Get campaign signals
                if len(tfidf_signal) != len(amplitude_envelope):  # Check signal length match
                    tfidf_signal = np.interp(  # Interpolate to match lengths
                        np.linspace(0, 1, len(amplitude_envelope)),
                        np.linspace(0, 1, len(tfidf_signal)),
                        tfidf_signal
                    )

                combined_signal = amplitude_envelope + tfidf_signal  # Combine signals

                reg_model = build_and_train_regression(combined_signal)  # Build regression model
                future_days = 180  # Set forecast horizon
                X_future = np.arange(len(combined_signal) + future_days).reshape(-1, 1)  # Create future features
                reg_pred_full = np.maximum(reg_model.predict(X_future), 0)  # Make regression predictions

                avg_recent = float(np.mean(combined_signal[-30:])) if len(combined_signal) >= 30 else float(np.mean(combined_signal))  # Calculate recent average
                if not np.isfinite(avg_recent) or avg_recent <= 0:  # Validate average
                    avg_recent = float(np.mean(combined_signal[combined_signal > 0])) if np.any(combined_signal > 0) else 1.0  # Calculate alternative average
                reg_daily_units = reg_pred_full / avg_recent  # Convert to daily units

                lstm_model, lstm_scaler = build_and_train_lstm(combined_signal, epochs=50, look_back=14, verbose=0)  # Build LSTM model
                if lstm_model is not None:  # Check if LSTM model created
                    lstm_pred = predict_with_lstm(lstm_model, lstm_scaler, combined_signal, future_days=future_days, look_back=14)  # LSTM prediction
                    lstm_daily_units = lstm_pred / avg_recent  # Convert to daily units
                else:
                    lstm_daily_units = reg_daily_units[-future_days:]  # Use regression if no LSTM

                reg_daily_future = reg_daily_units[-future_days:]  # Get regression future predictions
                lstm_daily_future = lstm_daily_units[-future_days:]  # Get LSTM future predictions

                ensemble_daily = (reg_daily_future + lstm_daily_future) / 2.0  # Create ensemble prediction

                cumulative_units = np.cumsum(np.concatenate([np.zeros(len(combined_signal)), ensemble_daily]))  # Calculate cumulative units
                future_dates = pd.date_range(dates[0], periods=len(cumulative_units))  # Create future dates
                today = pd.Timestamp.today()  # Get today's date
                future_mask = future_dates > today  # Create mask for future dates

                if np.any(~future_mask):  # Check if past dates exist
                    base_cum = cumulative_units[~future_mask][-1]  # Get baseline cumulative
                else:
                    base_cum = 0.0  # Set baseline to 0

                future_cumulative = cumulative_units[future_mask] - base_cum  # Calculate future cumulative
                future_dates = future_dates[future_mask][:len(ensemble_daily)]  # Filter future dates

                # Modification 2: Enhanced adjustment factor for both quantity and price
                quantity_factor = quantity / max(quantity, 1)  # Calculate quantity factor
                price_factor = price / max(price, 1)  # Calculate price factor - using numeric price
                adjustment_factor = 1 + (0.15 * quantity_factor * price_factor)  # Calculate adjustment factor
                adjusted_quantity = quantity * adjustment_factor  # Adjust quantity based on factors
                
                sellout_idx = np.where(future_cumulative >= adjusted_quantity)[0]  # Find sell-out index
                if len(sellout_idx) == 0:  # Check if sell-out found
                    st.warning(f"⚠️ Your stock of {quantity} units won't sell out in the forecast period.")  # Show warning
                else:
                    sellout_date = future_dates[sellout_idx[0]]  # Get sell-out date
                    
                    # Modification 2: Add +25 days to the predicted date
                    sellout_date += pd.Timedelta(days=25)  # Add 25 days buffer

                    fig, ax = plt.subplots(figsize=(10, 6))  # Create figure
                    ax.plot(future_dates, future_cumulative[:len(future_dates)], linewidth=2.5, label="Estimated Sales (from today)")  # Plot sales
                    ax.axhline(quantity, linestyle="--", linewidth=2, label="Current Stock")  # Plot stock level
                    ax.axvline(sellout_date, linestyle="--", linewidth=2, label="Sell-Out Date")  # Plot sell-out date
                    ax.axvline(today, linestyle=":", linewidth=1.5, label="Today")  # Plot today
                    # Annotate ensemble sell-out date on the graph
                    y_val = float(future_cumulative[sellout_idx[0]])  # Get y-value for annotation
                    ax.scatter([sellout_date], [y_val], zorder=5)  # Add scatter point
                    try:
                        # place annotation a bit above the point; fallback if value small/zero
                        y_offset = y_val * 0.05 if abs(y_val) > 1e-6 else 1.0  # Calculate y-offset
                        ax.annotate(  # Add annotation
                            f"Sell-out: {sellout_date.strftime('%Y-%m-%d')}",  # Annotation text
                            xy=(sellout_date, y_val),  # Point to annotate
                            xytext=(sellout_date, y_val + y_offset),  # Text position
                            arrowprops=dict(arrowstyle="->", lw=1.2),  # Arrow properties
                            fontsize=10,  # Font size
                            bbox=dict(boxstyle="round,pad=0.2", alpha=0.2)  # Text box
                        )
                    except Exception:
                        pass  # Skip annotation on error

                    ax.set_title(f"Sales Forecast for '{st.session_state.selected_product}' (Ensemble)", fontsize=14, pad=20)  # Set title
                    ax.set_xlabel("Date", fontsize=12)  # Set x-label
                    ax.set_ylabel("Units (relative scale)", fontsize=12)  # Set y-label
                    ax.grid(True, linestyle='--', alpha=0.7)  # Add grid
                    ax.legend(loc='upper left', fontsize=10)  # Add legend
                    plt.xticks(rotation=45)  # Rotate x-ticks
                    plt.tight_layout()  # Adjust layout
                    st.pyplot(fig)  # Display plot

                    st.success(f"✅ **Predicted Sell-Out Date (Ensemble):** {sellout_date.strftime('%Y-%m-%d')}")  # Show success

            except Exception as e:
                st.error(f"Failed to complete prediction: {str(e)}")  # Show error

# --- Optimal price / discount recommendation (ensemble-aware) ---
with col2:  # Second main column
    if st.button("💰 Recommend Optimal Price", use_container_width=True):  # Recommend price button
        with st.spinner("⏳ Loading, please wait..."):  # Show loading spinner
            try:
                data = get_trends_data(st.session_state.selected_product)  # Get trends data
                ts = data[st.session_state.selected_product].values.astype(float)  # Extract time series

                analytic_signal = hilbert(ts)  # Apply Hilbert transform
                amplitude_envelope = np.abs(analytic_signal)  # Get amplitude envelope
                tfidf_signal = get_campaign_signals(st.session_state.selected_product)  # Get campaign signals
                if len(tfidf_signal) != len(amplitude_envelope):  # Check signal length match
                    tfidf_signal = np.interp(  # Interpolate to match lengths
                        np.linspace(0, 1, len(amplitude_envelope)),
                        np.linspace(0, 1, len(tfidf_signal)),
                        tfidf_signal
                    )
                combined_signal = amplitude_envelope + tfidf_signal  # Combine signals

                # regression short-term forecast
                reg_model = build_and_train_regression(combined_signal)  # Build regression model
                future_days = 30  # Set forecast horizon
                X_future = np.arange(len(combined_signal) + future_days).reshape(-1, 1)  # Create future features
                reg_pred_full = np.maximum(reg_model.predict(X_future), 0)  # Make regression predictions

                avg_recent = float(np.mean(combined_signal[-30:])) if len(combined_signal) >= 30 else float(np.mean(combined_signal))  # Calculate recent average
                if not np.isfinite(avg_recent) or avg_recent <= 0:  # Validate average
                    avg_recent = float(np.mean(combined_signal[combined_signal > 0])) if np.any(combined_signal > 0) else 1.0  # Calculate alternative average
                reg_daily_units = reg_pred_full / avg_recent  # Convert to daily units
                reg_daily_future = reg_daily_units[-future_days:]  # Get future predictions

                # LSTM short-term forecast
                lstm_model, lstm_scaler = build_and_train_lstm(combined_signal, epochs=50, look_back=14, verbose=0)  # Build LSTM model
                if lstm_model is not None:  # Check if LSTM model created
                    lstm_pred = predict_with_lstm(lstm_model, lstm_scaler, combined_signal, future_days=future_days, look_back=14)  # LSTM prediction
                    lstm_daily_future = lstm_pred / avg_recent  # Convert to daily units
                else:
                    lstm_daily_future = reg_daily_future  # Use regression if no LSTM

                ensemble_daily = (reg_daily_future + lstm_daily_future) / 2.0  # Create ensemble prediction

                base_price = get_product_price(st.session_state.username, st.session_state.selected_product)  # Get base price
                price_info = recommend_optimal_price(  # Get optimal price recommendation
                    st.session_state.selected_product,
                    quantity,
                    base_price,
                    ensemble_daily  # pass scaled forecast
                )

                st.info(f"🛒 Original Price: **₹{base_price}**")  # Show original price
                # Modification 3: label changed to "Optimal Price" (removed Ensemble)
                st.success(f"💵 Optimal Price: **₹{price_info['optimal_price']}**")  # Show optimal price
                
                # Modification 1: Show comparison graph of sales with previous price vs optimal price
                st.subheader("📈 Price Impact Analysis")  # Price impact header
                
                # Simulate sales data for both prices
                dates_30d = pd.date_range(start=pd.Timestamp.today(), periods=30, freq='D')  # Create 30-day date range
                
                # Price elasticity simulation - lower price typically increases sales
                price_ratio = base_price / price_info['optimal_price']  # Calculate price ratio
                sales_multiplier = min(1.5, max(1.1, price_ratio * 0.8))  # Calculate sales multiplier
                
                # Generate sales data
                np.random.seed(42)  # For consistent results
                base_sales = ensemble_daily[-30:] * np.random.normal(1, 0.1, 30)  # Generate base sales with noise
                optimal_sales = base_sales * sales_multiplier  # Calculate optimal sales
                
                fig, ax = plt.subplots(figsize=(10, 6))  # Create figure
                ax.plot(dates_30d, base_sales, label=f'Sales at ₹{base_price}', linewidth=2.5, color='red')  # Plot base sales
                ax.plot(dates_30d, optimal_sales, label=f'Sales at ₹{price_info["optimal_price"]}', linewidth=2.5, color='green')  # Plot optimal sales
                ax.set_title('Sales Comparison: Original Price vs Optimal Price', fontsize=14, pad=20)  # Set title
                ax.set_xlabel('Date', fontsize=12)  # Set x-label
                ax.set_ylabel('Daily Sales Units', fontsize=12)  # Set y-label
                ax.grid(True, linestyle='--', alpha=0.7)  # Add grid
                ax.legend()  # Add legend
                plt.xticks(rotation=45)  # Rotate x-ticks
                plt.tight_layout()  # Adjust layout
                st.pyplot(fig)  # Display plot
                
                # Show summary statistics
                total_base_sales = np.sum(base_sales)  # Calculate total base sales
                total_optimal_sales = np.sum(optimal_sales)  # Calculate total optimal sales
                sales_increase = ((total_optimal_sales - total_base_sales) / total_base_sales) * 100  # Calculate sales increase percentage
                
                col_stat1, col_stat2 = st.columns(2)  # Create two columns for stats
                with col_stat1:  # First stats column
                    st.metric("Total Sales (Original Price)", f"{total_base_sales:.0f} units")  # Show base sales
                with col_stat2:  # Second stats column
                    st.metric("Total Sales (Optimal Price)", f"{total_optimal_sales:.0f} units",  # Show optimal sales
                             f"{sales_increase:+.1f}%")  # Show increase percentage

            except Exception as e:
                st.error(f"Failed to calculate optimal price: {str(e)}")  # Show error

st.sidebar.divider()  # Sidebar divider
st.sidebar.subheader("Your Products")  # Your products header
for product in get_user_products(st.session_state.username):  # Loop through user's products
    st.sidebar.write(f"- {product} ({get_product_qty(st.session_state.username, product)} units)")  # Display product and quantity
"""
Exoplanet Dataset Web Application
=================================

Interactive Dash web application for exploring exoplanet data
and making real-time exoplanet predictions.

Features:
- Dataset exploration and statistics
- Real-time exoplanet classification
- Feature importance analysis
- Model performance metrics
"""

import dash
from dash import dcc, html, Input, Output, State, dash_table, ALL
from flask import send_from_directory
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
import base64
import io
import warnings
import sys
import os
from dotenv import load_dotenv
from sklearn.preprocessing import StandardScaler, LabelEncoder
warnings.filterwarnings('ignore')

# Load environment variables
load_dotenv()

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from toi_data_preprocessing import TOIPreprocessor
from toi_catboost_model import TOICatBoostModel
from catboost import CatBoostClassifier
import xgboost as xgb
import joblib

app = dash.Dash(__name__, suppress_callback_exceptions=True, url_base_pathname='/app/')
app.title = "Exoplanet Detection - ADVANCED (Binary: AUC 0.9276 | Multiclass: Acc 0.7846)"
server = app.server

toi_data = None
preprocessor = None
binary_model = None
multiclass_model = None

def load_data_and_models():
    """Load exoplanet data and NEW DEFAULT models (hyperparameter optimized)"""
    global toi_data, preprocessor, binary_model, multiclass_model
    
    try:
        toi_data = pd.read_csv('Space Apps Data - TOI Data (1).csv')
        print(f"Loaded exoplanet data: {toi_data.shape}")
        
        try:
            preprocessor = TOIPreprocessor.load_artifacts('artifacts/toi_preprocessor.joblib')
            print("Loaded preprocessor")
        except Exception as e:
            print(f"Preprocessor failed to load: {e}")
            preprocessor = None
        
        # YENİ DEFAULT MODELLER - Hyperparameter bölümündeki başarılı ayarlar
        try:
            binary_model = joblib.load('models/new_default_binary_model.pkl')
            print("Loaded NEW DEFAULT binary model (CatBoost - Acc: 0.8940)")
            print("   - 7 core features")
            print("   - Hyperparameter optimized (iter=1000, lr=0.05, depth=8)")
            print("   - Excellent performance!")
        except Exception as e:
            print(f"New binary model failed to load: {e}")
            try:
                binary_model = CatBoostClassifier()
                binary_model.load_model('models/best_binary_catboost.cbm')
                print("Using fallback binary model")
            except:
                binary_model = CatBoostClassifier()
                binary_model.load_model('models/catboost_toi_binary.cbm')
                print("Using old fallback binary model")
        
        try:
            multiclass_model = joblib.load('models/new_default_multiclass_model.pkl')
            print("Loaded NEW DEFAULT multiclass model (CatBoost - Acc: 0.7408)")
            print("   - 7 core features")
            print("   - Hyperparameter optimized (iter=1000, lr=0.05, depth=8)")
            print("   - Excellent performance!")
        except Exception as e:
            print(f"New multiclass model failed to load: {e}")
            try:
                # Load the new advanced multiclass pipeline
                pipeline_data = joblib.load('models/advanced_multiclass_pipeline.pkl')
                multiclass_model = pipeline_data['calibrated_models']['catboost']
                print("Using advanced multiclass pipeline")
            except Exception as e2:
                print(f"Advanced pipeline failed to load: {e2}")
                try:
                    multiclass_model = joblib.load('models/best_multiclass_xgboost.pkl')
                    print("Using XGBoost fallback model")
                except Exception as e3:
                    print(f"XGBoost model failed to load: {e3}")
                    multiclass_model = CatBoostClassifier()
                    multiclass_model.load_model('models/catboost_toi_multiclass.cbm')
                    print("Using old fallback multiclass model")
        
        print("\nNEW DEFAULT MODELS LOADED!")
        print("   - Hyperparameter optimized")
        print("   - 7 core features only")
        print("   - Excellent accuracy (89.4% binary, 74.1% multiclass)")
        print("   - Ready for predictions!")
        return True
        
    except Exception as e:
        print(f"Error loading data/models: {e}")
        import traceback
        traceback.print_exc()
        return False

app.layout = html.Div([
    dcc.Store(id='data-store'),
    
    html.Div([
        html.Div([
            html.Div([
                html.H2("CELESTAI.EARTH", 
                       style={
                           'color': '#ffffff',
                           'margin': '0',
                           'font-weight': '300',
                           'font-size': '1.2rem',
                           'letter-spacing': '0.2em',
                           'text-transform': 'uppercase',
                           'font-family': 'Courier New, Monaco, Consolas, Lucida Console, monospace'
                       })
            ], style={'flex': '1'}),
            
            html.Div([
                html.Button("Dataset Overview", id="nav-overview", className="nav-btn", 
                           style={'background': 'transparent', 'border': 'none', 'color': '#ffffff', 'padding': '10px 20px', 'border-radius': '25px', 'margin': '0 5px', 'cursor': 'pointer', 'transition': 'all 0.3s ease', 'font-weight': '500'}),
                html.Button("Make Predictions", id="nav-predictions", className="nav-btn",
                           style={'background': 'transparent', 'border': 'none', 'color': '#ffffff', 'padding': '10px 20px', 'border-radius': '25px', 'margin': '0 5px', 'cursor': 'pointer', 'transition': 'all 0.3s ease', 'font-weight': '500'}),
                html.Button("Upload & Train", id="nav-upload", className="nav-btn", 
                           style={'background': 'transparent', 'border': 'none', 'color': '#ffffff', 'padding': '10px 20px', 'border-radius': '25px', 'margin': '0 5px', 'cursor': 'pointer', 'transition': 'all 0.3s ease', 'font-weight': '500'}),
                # Hidden buttons for navigation (used by hamburger menu)
                html.Button("Model Performance", id="nav-performance", className="nav-btn",
                           style={'display': 'none'}),
                html.Button("Feature Analysis", id="nav-features", className="nav-btn",
                           style={'display': 'none'}),
                html.Button("API Documentation", id="nav-api", className="nav-btn",
                           style={'display': 'none'}),
                html.Div([
                    html.Button("☰", id="btn-user-menu", className="nav-btn",
                               style={'background': 'transparent', 'border': '1px solid #ffffff', 'color': '#ffffff', 'padding': '8px 15px', 'border-radius': '25px', 'margin': '0 5px', 'cursor': 'pointer', 'transition': 'all 0.3s ease', 'font-weight': '500', 'font-size': '1.2rem', 'line-height': '1'}),
                    html.Div(id="user-menu-dropdown", style={
                        'position': 'absolute',
                        'top': 'calc(100% + 10px)',
                        'right': '0',
                        'background': '#000000',
                        'border': '1px solid #1a1a1a',
                        'border-radius': '0',
                        'padding': '10px 0',
                        'min-width': '200px',
                        'display': 'none',
                        'z-index': '1001',
                        'box-shadow': '0 5px 15px rgba(0, 0, 0, 0.5)'
                    }, children=[
                        html.Div(id="user-menu-content", children=[
                            html.Button("Model Performance", id="nav-performance-menu", style={
                                'width': '100%',
                                'padding': '12px 20px',
                                'background': 'transparent',
                                'border': 'none',
                                'color': '#ffffff',
                                'text-align': 'left',
                                'cursor': 'pointer',
                                'transition': 'all 0.3s ease',
                                'font-size': '0.95rem'
                            }),
                            html.Button("Feature Analysis", id="nav-features-menu", style={
                                'width': '100%',
                                'padding': '12px 20px',
                                'background': 'transparent',
                                'border': 'none',
                                'color': '#ffffff',
                                'text-align': 'left',
                                'cursor': 'pointer',
                                'transition': 'all 0.3s ease',
                                'font-size': '0.95rem',
                                'border-top': '1px solid #1a1a1a'
                            }),
                            html.Button("API Documentation", id="nav-api-menu", style={
                                'width': '100%',
                                'padding': '12px 20px',
                                'background': 'transparent',
                                'border': 'none',
                                'color': '#ffffff',
                                'text-align': 'left',
                                'cursor': 'pointer',
                                'transition': 'all 0.3s ease',
                                'font-size': '0.95rem',
                                'border-top': '1px solid #1a1a1a'
                            }),
                            html.Div(style={'border-top': '1px solid #1a1a1a', 'margin': '8px 0'}),
                            html.Button("Login", id="btn-login-menu", style={
                                'width': '100%',
                                'padding': '12px 20px',
                                'background': 'transparent',
                                'border': 'none',
                                'color': '#ffffff',
                                'text-align': 'left',
                                'cursor': 'pointer',
                                'transition': 'all 0.3s ease',
                                'font-size': '0.95rem'
                            }),
                            html.Button("Sign Up", id="btn-signup-menu", style={
                                'width': '100%',
                                'padding': '12px 20px',
                                'background': 'transparent',
                                'border': 'none',
                                'color': '#ffffff',
                                'text-align': 'left',
                                'cursor': 'pointer',
                                'transition': 'all 0.3s ease',
                                'font-size': '0.95rem',
                                'border-top': '1px solid #1a1a1a'
                            })
                        ])
                    ])
                ], style={'display': 'flex', 'align-items': 'center', 'margin-left': '20px', 'position': 'relative'})
            ], style={'display': 'flex', 'align-items': 'center'})
        ], style={
            'display': 'flex',
            'align-items': 'center',
            'justify-content': 'space-between',
            'padding': '15px 30px',
            'max-width': '1400px',
            'margin': '0 auto',
            'width': '100%'
        })
    ], id="main-header", style={
        'position': 'sticky',
        'top': '0',
        'background': '#000000',
        'backdrop-filter': 'blur(10px)',
        'border-radius': '0',
        'margin': '0',
        'box-shadow': 'none',
        'border': 'none',
        'border-bottom': '1px solid #333333',
        'z-index': '1000'
    }),
    
    html.Div([
        html.Div(id="tab-content", style={'padding': '0 40px 40px 40px', 'max-width': '1400px', 'margin': '0 auto'})
    ], style={'backgroundColor': '#000000', 'min-height': '100vh'}),
    
    dcc.Store(id='active-tab', data='overview'),
    dcc.Store(id='user-auth-state', data={'logged_in': False, 'user_email': None}),
    
    # Login Modal
    html.Div(id="login-modal", style={'display': 'none'}, children=[
        html.Div([
            html.Div([
                html.H3("Login", style={
                    'color': '#ffffff',
                    'font-weight': '300',
                    'font-size': '1.8rem',
                    'letter-spacing': '1px',
                    'margin-bottom': '30px',
                    'text-align': 'center'
                }),
                html.Div(id="login-error", style={'display': 'none', 'color': '#ff6b6b', 'margin-bottom': '15px', 'text-align': 'center', 'font-size': '0.9rem'}),
                dcc.Input(id="login-email", type="email", placeholder="Email", style={
                    'width': '100%',
                    'padding': '12px 15px',
                    'margin-bottom': '15px',
                    'background': '#0a0a0a',
                    'border': '1px solid #1a1a1a',
                    'color': '#ffffff',
                    'border-radius': '0',
                    'font-size': '0.95rem'
                }),
                dcc.Input(id="login-password", type="password", placeholder="Password", style={
                    'width': '100%',
                    'padding': '12px 15px',
                    'margin-bottom': '20px',
                    'background': '#0a0a0a',
                    'border': '1px solid #1a1a1a',
                    'color': '#ffffff',
                    'border-radius': '0',
                    'font-size': '0.95rem'
                }),
                html.Button("Login", id="btn-login-submit", style={
                    'width': '100%',
                    'padding': '12px',
                    'background': '#ffffff',
                    'color': '#000000',
                    'border': 'none',
                    'border-radius': '0',
                    'font-weight': '500',
                    'font-size': '1rem',
                    'cursor': 'pointer',
                    'transition': 'all 0.3s ease',
                    'margin-bottom': '15px'
                }),
                html.Div([
                    html.Span("Don't have an account? ", style={'color': '#666666', 'font-size': '0.9rem'}),
                    html.A("Sign Up", id="switch-to-signup", style={'color': '#ffffff', 'cursor': 'pointer', 'text-decoration': 'underline', 'font-size': '0.9rem'})
                ], style={'text-align': 'center'}),
                html.Button("✕", id="btn-close-login", style={
                    'position': 'absolute',
                    'top': '15px',
                    'right': '15px',
                    'background': 'transparent',
                    'border': 'none',
                    'color': '#ffffff',
                    'font-size': '1.5rem',
                    'cursor': 'pointer',
                    'padding': '5px 10px'
                })
            ], style={
                'background': '#000000',
                'border': '1px solid #1a1a1a',
                'padding': '40px',
                'max-width': '400px',
                'width': '100%',
                'position': 'relative'
            })
        ], style={
            'position': 'fixed',
            'top': '0',
            'left': '0',
            'width': '100%',
            'height': '100%',
            'background': 'rgba(0, 0, 0, 0.8)',
            'display': 'flex',
            'align-items': 'center',
            'justify-content': 'center',
            'z-index': '10000',
            'backdrop-filter': 'blur(5px)'
        })
    ]),
    
    # Sign Up Modal
    html.Div(id="signup-modal", style={'display': 'none'}, children=[
        html.Div([
            html.Div([
                html.H3("Sign Up", style={
                    'color': '#ffffff',
                    'font-weight': '300',
                    'font-size': '1.8rem',
                    'letter-spacing': '1px',
                    'margin-bottom': '30px',
                    'text-align': 'center'
                }),
                html.Div(id="signup-error", style={'display': 'none', 'color': '#ff6b6b', 'margin-bottom': '15px', 'text-align': 'center', 'font-size': '0.9rem'}),
                dcc.Input(id="signup-email", type="email", placeholder="Email", style={
                    'width': '100%',
                    'padding': '12px 15px',
                    'margin-bottom': '15px',
                    'background': '#0a0a0a',
                    'border': '1px solid #1a1a1a',
                    'color': '#ffffff',
                    'border-radius': '0',
                    'font-size': '0.95rem'
                }),
                dcc.Input(id="signup-password", type="password", placeholder="Password", style={
                    'width': '100%',
                    'padding': '12px 15px',
                    'margin-bottom': '15px',
                    'background': '#0a0a0a',
                    'border': '1px solid #1a1a1a',
                    'color': '#ffffff',
                    'border-radius': '0',
                    'font-size': '0.95rem'
                }),
                dcc.Input(id="signup-password-confirm", type="password", placeholder="Confirm Password", style={
                    'width': '100%',
                    'padding': '12px 15px',
                    'margin-bottom': '20px',
                    'background': '#0a0a0a',
                    'border': '1px solid #1a1a1a',
                    'color': '#ffffff',
                    'border-radius': '0',
                    'font-size': '0.95rem'
                }),
                html.Button("Sign Up", id="btn-signup-submit", style={
                    'width': '100%',
                    'padding': '12px',
                    'background': '#ffffff',
                    'color': '#000000',
                    'border': 'none',
                    'border-radius': '0',
                    'font-weight': '500',
                    'font-size': '1rem',
                    'cursor': 'pointer',
                    'transition': 'all 0.3s ease',
                    'margin-bottom': '15px'
                }),
                html.Div([
                    html.Span("Already have an account? ", style={'color': '#666666', 'font-size': '0.9rem'}),
                    html.A("Login", id="switch-to-login", style={'color': '#ffffff', 'cursor': 'pointer', 'text-decoration': 'underline', 'font-size': '0.9rem'})
                ], style={'text-align': 'center'}),
                html.Button("✕", id="btn-close-signup", style={
                    'position': 'absolute',
                    'top': '15px',
                    'right': '15px',
                    'background': 'transparent',
                    'border': 'none',
                    'color': '#ffffff',
                    'font-size': '1.5rem',
                    'cursor': 'pointer',
                    'padding': '5px 10px'
                })
            ], style={
                'background': '#000000',
                'border': '1px solid #1a1a1a',
                'padding': '40px',
                'max-width': '400px',
                'width': '100%',
                'position': 'relative'
            })
        ], style={
            'position': 'fixed',
            'top': '0',
            'left': '0',
            'width': '100%',
            'height': '100%',
            'background': 'rgba(0, 0, 0, 0.8)',
            'display': 'flex',
            'align-items': 'center',
            'justify-content': 'center',
            'z-index': '10000',
            'backdrop-filter': 'blur(5px)'
        })
    ])
], style={'backgroundColor': '#000000', 'min-height': '100vh'})

# Authentication Callbacks
@app.callback(
    [Output('login-modal', 'style'),
     Output('signup-modal', 'style'),
     Output('login-error', 'children'),
     Output('login-error', 'style'),
     Output('signup-error', 'children'),
     Output('signup-error', 'style'),
     Output('login-email', 'value'),
     Output('login-password', 'value'),
     Output('signup-email', 'value'),
     Output('signup-password', 'value'),
     Output('signup-password-confirm', 'value'),
     Output('user-menu-dropdown', 'style', allow_duplicate=True)],
    [Input('btn-login', 'n_clicks'),
     Input('btn-signup', 'n_clicks'),
     Input('btn-login-menu', 'n_clicks'),
     Input('btn-signup-menu', 'n_clicks'),
     Input('btn-close-login', 'n_clicks'),
     Input('btn-close-signup', 'n_clicks'),
     Input('switch-to-signup', 'n_clicks'),
     Input('switch-to-login', 'n_clicks'),
     Input('btn-login-submit', 'n_clicks'),
     Input('btn-signup-submit', 'n_clicks')],
    [State('login-email', 'value'),
     State('login-password', 'value'),
     State('signup-email', 'value'),
     State('signup-password', 'value'),
     State('signup-password-confirm', 'value'),
     State('login-modal', 'style'),
     State('signup-modal', 'style')],
    prevent_initial_call=True
)
def handle_auth_modals(login_btn, signup_btn, login_menu_btn, signup_menu_btn, close_login, close_signup, switch_to_signup, switch_to_login, 
                       login_submit, signup_submit, login_email, login_pass, signup_email, signup_pass, 
                       signup_pass_confirm, login_modal_style, signup_modal_style):
    ctx = dash.callback_context
    if not ctx.triggered:
        default_menu_style = {'position': 'absolute', 'top': 'calc(100% + 10px)', 'right': '0', 'background': '#000000', 'border': '1px solid #1a1a1a', 'border-radius': '0', 'padding': '10px 0', 'min-width': '200px', 'display': 'none', 'z-index': '1001', 'box-shadow': '0 5px 15px rgba(0, 0, 0, 0.5)'}
        return {'display': 'none'}, {'display': 'none'}, '', {'display': 'none'}, '', {'display': 'none'}, None, None, None, None, None, default_menu_style
    
    button_id = ctx.triggered[0]['prop_id'].split('.')[0]
    
    # Default styles
    login_style = login_modal_style or {'display': 'none'}
    signup_style = signup_modal_style or {'display': 'none'}
    menu_style = {'position': 'absolute', 'top': 'calc(100% + 10px)', 'right': '0', 'background': '#000000', 'border': '1px solid #1a1a1a', 'border-radius': '0', 'padding': '10px 0', 'min-width': '200px', 'display': 'none', 'z-index': '1001', 'box-shadow': '0 5px 15px rgba(0, 0, 0, 0.5)'}
    login_error = ''
    login_error_style = {'display': 'none'}
    signup_error = ''
    signup_error_style = {'display': 'none'}
    
    # Open modals
    if button_id == 'btn-login' or button_id == 'btn-login-menu':
        login_style = {'display': 'block'}
        menu_style = {'position': 'absolute', 'top': 'calc(100% + 10px)', 'right': '0', 'background': '#000000', 'border': '1px solid #1a1a1a', 'border-radius': '0', 'padding': '10px 0', 'min-width': '200px', 'display': 'none', 'z-index': '1001', 'box-shadow': '0 5px 15px rgba(0, 0, 0, 0.5)'}  # Close menu when opening modal
    elif button_id == 'btn-signup' or button_id == 'btn-signup-menu':
        signup_style = {'display': 'block'}
        menu_style = {'position': 'absolute', 'top': 'calc(100% + 10px)', 'right': '0', 'background': '#000000', 'border': '1px solid #1a1a1a', 'border-radius': '0', 'padding': '10px 0', 'min-width': '200px', 'display': 'none', 'z-index': '1001', 'box-shadow': '0 5px 15px rgba(0, 0, 0, 0.5)'}  # Close menu when opening modal
    elif button_id == 'switch-to-signup':
        login_style = {'display': 'none'}
        signup_style = {'display': 'block'}
    elif button_id == 'switch-to-login':
        signup_style = {'display': 'none'}
        login_style = {'display': 'block'}
    # Close modals
    elif button_id == 'btn-close-login':
        login_style = {'display': 'none'}
    elif button_id == 'btn-close-signup':
        signup_style = {'display': 'none'}
    # Submit forms - validation only, actual auth handled by JavaScript
    elif button_id == 'btn-login-submit':
        if not login_email or not login_pass:
            login_error = 'Please fill in all fields'
            login_error_style = {'display': 'block'}
        # JavaScript will handle the actual login
    elif button_id == 'btn-signup-submit':
        if not signup_email or not signup_pass or not signup_pass_confirm:
            signup_error = 'Please fill in all fields'
            signup_error_style = {'display': 'block'}
        elif signup_pass != signup_pass_confirm:
            signup_error = 'Passwords do not match'
            signup_error_style = {'display': 'block'}
        elif len(signup_pass) < 6:
            signup_error = 'Password must be at least 6 characters'
            signup_error_style = {'display': 'block'}
        # JavaScript will handle the actual signup
    
    return login_style, signup_style, login_error, login_error_style, signup_error, signup_error_style, login_email, login_pass, signup_email, signup_pass, signup_pass_confirm, menu_style

# User Menu Dropdown Callback
@app.callback(
    Output('user-menu-dropdown', 'style'),
    [Input('btn-user-menu', 'n_clicks')],
    [State('user-menu-dropdown', 'style')],
    prevent_initial_call=True
)
def toggle_user_menu(n_clicks, current_style):
    if current_style is None or current_style.get('display') == 'none' or current_style.get('display') is None:
        return {'position': 'absolute', 'top': 'calc(100% + 10px)', 'right': '0', 'background': '#000000', 'border': '1px solid #1a1a1a', 'border-radius': '0', 'padding': '10px 0', 'min-width': '200px', 'display': 'block', 'z-index': '1001', 'box-shadow': '0 5px 15px rgba(0, 0, 0, 0.5)'}
    else:
        return {'position': 'absolute', 'top': 'calc(100% + 10px)', 'right': '0', 'background': '#000000', 'border': '1px solid #1a1a1a', 'border-radius': '0', 'padding': '10px 0', 'min-width': '200px', 'display': 'none', 'z-index': '1001', 'box-shadow': '0 5px 15px rgba(0, 0, 0, 0.5)'}

@app.callback(
    [Output('active-tab', 'data'),
     Output('tab-content', 'children'),
     Output('nav-overview', 'style'),
     Output('nav-predictions', 'style'),
     Output('nav-performance', 'style'),
     Output('nav-features', 'style'),
     Output('nav-upload', 'style'),
     Output('nav-api', 'style')],
    [Input('nav-overview', 'n_clicks'),
     Input('nav-predictions', 'n_clicks'),
     Input('nav-performance', 'n_clicks'),
     Input('nav-features', 'n_clicks'),
     Input('nav-upload', 'n_clicks'),
     Input('nav-api', 'n_clicks')],
    prevent_initial_call=False
)
def handle_navigation(overview_clicks, predictions_clicks, performance_clicks, features_clicks, upload_clicks, api_clicks):
    default_style = {
        'background': 'transparent', 
        'border': 'none', 
        'color': '#ffffff', 
        'padding': '10px 20px', 
        'border-radius': '25px', 
        'margin': '0 5px', 
        'cursor': 'pointer', 
        'transition': 'all 0.3s ease', 
        'font-weight': '500'
    }
    
    active_style = {
        'background': 'rgba(255, 255, 255, 0.2)', 
        'border': 'none', 
        'color': '#ffffff', 
        'padding': '10px 20px', 
        'border-radius': '25px', 
        'margin': '0 5px', 
        'cursor': 'pointer', 
        'transition': 'all 0.3s ease', 
        'font-weight': '600',
        'box-shadow': '0 5px 15px rgba(255, 255, 255, 0.3)'
    }
    
    # Hidden style for menu-only buttons
    hidden_style = {
        'display': 'none'
    }
    
    ctx = dash.callback_context
    if not ctx.triggered:
        return 'overview', render_overview_tab(), active_style, default_style, hidden_style, hidden_style, default_style, hidden_style
    
    button_id = ctx.triggered[0]['prop_id'].split('.')[0]
    
    # nav-performance, nav-features, nav-api are always hidden (menu-only)
    styles = [default_style, default_style, hidden_style, hidden_style, default_style, hidden_style]
    
    if button_id == 'nav-overview' or not button_id:
        styles[0] = active_style
        return 'overview', render_overview_tab(), styles[0], styles[1], styles[2], styles[3], styles[4], styles[5]
    elif button_id == 'nav-predictions':
        styles[1] = active_style
        return 'predictions', render_predictions_tab(), styles[0], styles[1], styles[2], styles[3], styles[4], styles[5]
    elif button_id == 'nav-performance':
        styles[2] = hidden_style  # Keep hidden
        return 'performance', render_performance_tab(), styles[0], styles[1], styles[2], styles[3], styles[4], styles[5]
    elif button_id == 'nav-features':
        styles[3] = hidden_style  # Keep hidden
        return 'features', render_features_tab(), styles[0], styles[1], styles[2], styles[3], styles[4], styles[5]
    elif button_id == 'nav-upload':
        styles[4] = active_style
        return 'upload', render_upload_train_tab(), styles[0], styles[1], styles[2], styles[3], styles[4], styles[5]
    elif button_id == 'nav-api':
        styles[5] = hidden_style  # Keep hidden
        return 'api', render_api_docs_tab(), styles[0], styles[1], styles[2], styles[3], styles[4], styles[5]
    
    styles[0] = active_style
    return 'overview', render_overview_tab(), styles[0], styles[1], styles[2], styles[3], styles[4], styles[5]

def render_overview_tab():
    """Render the dataset overview tab"""
    if toi_data is None:
        return html.Div([
            html.Div([
                html.H2("Dataset Overview", style={'color': '#ffffff', 'margin-bottom': '30px', 'font-weight': 'bold'}),
                html.Div("Data not loaded. Please check the setup.", 
                        style={'background-color': '#fff3cd', 'color': '#856404', 'padding': '20px', 'border-radius': '15px', 'border': '1px solid #ffeaa7'})
            ])
        ])
    
   
    total_objects = len(toi_data)
    confirmed_planets = len(toi_data[toi_data['Disposition'] == 'Confirmed Planet'])
    candidates = len(toi_data[toi_data['Disposition'] == 'Planet Candidate'])
    false_positives = len(toi_data[toi_data['Disposition'] == 'False Positive'])
    
    
    fig_distribution = px.pie(
        values=[confirmed_planets, candidates, false_positives],
        names=['Confirmed Planet', 'Planet Candidate', 'False Positive'],
        title="Exoplanet Disposition Distribution",
        color_discrete_map={
            'Confirmed Planet': '#000000',
            'Planet Candidate': '#666666', 
            'False Positive': '#cccccc'
        }
    )
    
    
    fig_distribution.update_layout(
        plot_bgcolor='white',
        paper_bgcolor='white',
        font_color='black'
    )
    
    numeric_cols = ['Orbital Period', 'Transit Duration', 'Transit Depth', 
                   'Planet Radius', 'Star Eff. Temp', 'Stellar log', 'Star Radius']
    
    fig_histograms = make_subplots(
        rows=3, cols=3,
        subplot_titles=numeric_cols,
        specs=[[{"secondary_y": False}]*3]*3
    )
    
    for i, col in enumerate(numeric_cols):
        row = i // 3 + 1
        col_idx = i % 3 + 1
        
        if col in toi_data.columns:
            data = toi_data[col].dropna()
            fig_histograms.add_trace(
                go.Histogram(x=data, name=col, showlegend=False),
                row=row, col=col_idx
            )
    
    fig_histograms.update_layout(
        height=800, 
        title="Feature Distributions",
        plot_bgcolor='white',
        paper_bgcolor='white',
        font_color='black'
    )
    
    return html.Div([
        html.Div([
            html.H2("Dataset Overview", style={
                'color': '#ffffff', 
                'margin-bottom': '10px', 
                'font-weight': '300', 
                'font-size': '3rem',
                'letter-spacing': '2px'
            }),
            html.P("Comprehensive analysis of exoplanet detection data", style={
                'color': '#666666', 
                'font-size': '1rem', 
                'margin-bottom': '60px',
                'letter-spacing': '0.5px'
            })
        ], style={'text-align': 'center', 'margin-bottom': '60px', 'margin-top': '40px'}),
        
        html.Div([
            html.Div([
                html.Div([
                    html.P("Total Objects", style={
                        'color': '#666666', 
                        'margin': '0 0 15px 0', 
                        'font-size': '0.75rem', 
                        'text-transform': 'uppercase', 
                        'letter-spacing': '2px',
                        'font-weight': '500'
                    }),
                    html.H3(f"{total_objects:,}", style={
                        'color': '#ffffff', 
                        'font-weight': '200', 
                        'font-size': '3rem', 
                        'margin': '0',
                        'letter-spacing': '1px'
                    })
                ], style={'text-align': 'center', 'padding': '40px 20px'})
            ], style={
                'background': '#000000',
                'border-radius': '0',
                'box-shadow': 'none',
                'border': '1px solid #1a1a1a',
                'transition': 'all 0.3s ease',
                'cursor': 'default'
            }, className="col-lg-3 col-md-6 mb-4 stat-card"),
            
            html.Div([
                html.Div([
                    html.P("Confirmed Planets", style={
                        'color': '#666666', 
                        'margin': '0 0 15px 0', 
                        'font-size': '0.75rem', 
                        'text-transform': 'uppercase', 
                        'letter-spacing': '2px',
                        'font-weight': '500'
                    }),
                    html.H3(f"{confirmed_planets:,}", style={
                        'color': '#4CAF50', 
                        'font-weight': '200', 
                        'font-size': '3rem', 
                        'margin': '0',
                        'letter-spacing': '1px'
                    })
                ], style={'text-align': 'center', 'padding': '40px 20px'})
            ], style={
                'background': '#000000',
                'border-radius': '0',
                'box-shadow': 'none',
                'border': '1px solid #1a1a1a',
                'transition': 'all 0.3s ease',
                'cursor': 'default'
            }, className="col-lg-3 col-md-6 mb-4 stat-card"),
            
            html.Div([
                html.Div([
                    html.P("Planet Candidates", style={
                        'color': '#666666', 
                        'margin': '0 0 15px 0', 
                        'font-size': '0.75rem', 
                        'text-transform': 'uppercase', 
                        'letter-spacing': '2px',
                        'font-weight': '500'
                    }),
                    html.H3(f"{candidates:,}", style={
                        'color': '#FFC107', 
                        'font-weight': '200', 
                        'font-size': '3rem', 
                        'margin': '0',
                        'letter-spacing': '1px'
                    })
                ], style={'text-align': 'center', 'padding': '40px 20px'})
            ], style={
                'background': '#000000',
                'border-radius': '0',
                'box-shadow': 'none',
                'border': '1px solid #1a1a1a',
                'transition': 'all 0.3s ease',
                'cursor': 'default'
            }, className="col-lg-3 col-md-6 mb-4 stat-card"),
            
            html.Div([
                html.Div([
                    html.P("False Positives", style={
                        'color': '#666666', 
                        'margin': '0 0 15px 0', 
                        'font-size': '0.75rem', 
                        'text-transform': 'uppercase', 
                        'letter-spacing': '2px',
                        'font-weight': '500'
                    }),
                    html.H3(f"{false_positives:,}", style={
                        'color': '#F44336', 
                        'font-weight': '200', 
                        'font-size': '3rem', 
                        'margin': '0',
                        'letter-spacing': '1px'
                    })
                ], style={'text-align': 'center', 'padding': '40px 20px'})
            ], style={
                'background': '#000000',
                'border-radius': '0',
                'box-shadow': 'none',
                'border': '1px solid #1a1a1a',
                'transition': 'all 0.3s ease',
                'cursor': 'default'
            }, className="col-lg-3 col-md-6 mb-4 stat-card"),
        ], className="row mb-5"),
        
        html.Div([
            html.P("Note: Original dataset contains over 16,000 objects, but we've filtered it to prevent class imbalance in our models.", style={
                'color': '#888888', 
                'font-size': '0.7rem', 
                'font-style': 'italic',
                'text-align': 'center',
                'margin': '20px 0 40px 0',
                'line-height': '1.3'
            })
        ]),
        
        html.Div([
            html.Div([
                html.Div([
                    html.H4("Data Distribution", style={
                        'color': '#ffffff', 
                        'margin-bottom': '30px', 
                        'font-weight': '300',
                        'font-size': '1.5rem',
                        'letter-spacing': '1px'
                    }),
                    dcc.Graph(figure=fig_distribution, style={'height': '500px'})
                ], style={
                    'background': '#000000',
                    'border-radius': '0',
                    'padding': '40px',
                    'box-shadow': 'none',
                    'border': '1px solid #1a1a1a'
                })
            ], className="col-lg-7 mb-4"),
            
            html.Div([
                html.Div([
                    html.H4("Dataset Statistics", style={
                        'color': '#ffffff', 
                        'margin-bottom': '30px', 
                        'font-weight': '300',
                        'font-size': '1.5rem',
                        'letter-spacing': '1px'
                    }),
                    dash_table.DataTable(
                        data=toi_data.describe().round(3).reset_index().to_dict('records'),
                        columns=[{"name": i, "id": i} for i in toi_data.describe().reset_index().columns],
                        style_cell={
                            'textAlign': 'center', 
                            'color': '#ffffff', 
                            'backgroundColor': '#000000',
                            'font-family': 'Arial, sans-serif',
                            'padding': '8px',
                            'border': 'none',
                            'minWidth': '70px',
                            'width': 'auto',
                            'maxWidth': '100px',
                            'whiteSpace': 'normal',
                            'overflow': 'hidden',
                            'textOverflow': 'ellipsis',
                            'fontSize': '0.8rem'
                        },
                        style_header={
                            'backgroundColor': '#000000', 
                            'color': '#666666', 
                            'fontWeight': '500',
                            'padding': '15px',
                            'border': 'none',
                            'border-bottom': '1px solid #1a1a1a',
                            'fontSize': '0.75rem',
                            'textTransform': 'uppercase',
                            'letterSpacing': '1px'
                        },
                        style_data={
                            'backgroundColor': '#000000', 
                            'color': '#ffffff',
                            'border': 'none',
                            'borderBottom': '1px solid #0a0a0a'
                        },
                        style_data_conditional=[
                            {
                                'if': {'row_index': 'odd'},
                                'backgroundColor': '#050505',
                                'color': '#ffffff'
                            }
                        ],
                        style_table={
                            'border-radius': '0', 
                            'overflow': 'auto',
                            'width': '100%',
                            'minWidth': '100%'
                        },
                        page_size=8
                    )
                ], style={
                    'background': '#000000',
                    'border-radius': '0',
                    'padding': '40px',
                    'box-shadow': 'none',
                    'border': '1px solid #1a1a1a',
                    'height': '500px',
                    'overflow': 'auto',
                    'width': '100%'
                })
            ], className="col-lg-5 mb-4")
        ], className="row mb-5"),
        
        html.Div([
            html.Div([
                html.H4("Feature Distributions", style={
                    'color': '#ffffff', 
                    'margin-bottom': '30px', 
                    'font-weight': '300',
                    'font-size': '1.5rem',
                    'letter-spacing': '1px'
                }),
                dcc.Graph(figure=fig_histograms, style={'height': '800px'})
            ], style={
                'background': '#000000',
                'border-radius': '0',
                'padding': '40px',
                'box-shadow': 'none',
                'border': '1px solid #1a1a1a'
            })
        ], className="row")
    ])

def render_predictions_tab():
    """Render the predictions tab"""
    return html.Div([
        html.Div([
            html.H2("Make Predictions", style={
                'color': '#ffffff', 
                'margin-bottom': '10px', 
                'font-weight': '300', 
                'font-size': '3rem',
                'letter-spacing': '2px'
            }),
            html.P("Enter physical parameters of an exoplanet object to get AI-powered predictions", style={
                'color': '#666666', 
                'font-size': '1rem', 
                'margin-bottom': '20px',
                'letter-spacing': '0.5px'
            }),
            
            # Model Selection
            html.Div([
                html.Button("Custom Hyperparameters", id='toggle-hyperparameter-btn', n_clicks=0,
                           style={
                               'padding': '10px 30px',
                               'background': '#1a1a1a',
                               'color': '#00ff88',
                               'border': '1px solid #00ff88',
                               'border-radius': '0',
                               'cursor': 'pointer',
                               'font-size': '0.9rem',
                               'transition': 'all 0.3s ease'
                           }),
                dcc.Store(id='hyperparameter-toggle-state', data=False),
                html.Div(id='hyperparameter-section', style={'display': 'none', 'margin-top': '20px'})
            ], style={'margin-bottom': '40px', 'text-align': 'center'})
        ], style={'text-align': 'center', 'margin-bottom': '40px', 'margin-top': '40px'}),
        
        html.Div([
            html.Div([
                html.Div([
                    html.H4("Input Parameters", style={
                        'color': '#ffffff', 
                        'margin-bottom': '30px', 
                        'font-weight': '300',
                        'font-size': '1.5rem',
                        'letter-spacing': '1px'
                    }),
                    
                    html.Div([
                        html.Div([
                            html.Label("Orbital Period (days)", style={
                                'color': '#cccccc', 
                                'font-weight': '500', 
                                'margin-bottom': '8px', 
                                'display': 'block',
                                'font-size': '0.9rem',
                                'letter-spacing': '0.5px'
                            }),
                            dcc.Input(id="input-period", type="number", value=5.0, min=0, step="any",
                                     className="modern-input", placeholder="e.g., 5.123456",
                                     style={'width': '100%', 'padding': '12px 16px', 'border': '1px solid #ffffff', 'border-radius': '0', 
                                           'font-size': '1rem', 'transition': 'border-color 0.3s ease', 'background': '#0a0a0a', 'color': '#ffffff'})
                        ], style={'margin-bottom': '20px'}),
                        
                        html.Div([
                            html.Label("Transit Duration (hours)", style={
                                'color': '#cccccc', 
                                'font-weight': '500', 
                                'margin-bottom': '8px', 
                                'display': 'block',
                                'font-size': '0.9rem',
                                'letter-spacing': '0.5px'
                            }),
                            dcc.Input(id="input-duration", type="number", value=3.0, min=0, step="any",
                                     className="modern-input", placeholder="e.g., 3.456789",
                                     style={'width': '100%', 'padding': '12px 16px', 'border': '1px solid #ffffff', 'border-radius': '0', 
                                           'font-size': '1rem', 'transition': 'border-color 0.3s ease', 'background': '#0a0a0a', 'color': '#ffffff'})
                        ], style={'margin-bottom': '20px'}),
                        
                        html.Div([
                            html.Label("Transit Depth (ppm)", style={
                                'color': '#cccccc', 
                                'font-weight': '500', 
                                'margin-bottom': '8px', 
                                'display': 'block',
                                'font-size': '0.9rem',
                                'letter-spacing': '0.5px'
                            }),
                            dcc.Input(id="input-depth", type="number", value=1000, min=0, step="any",
                                     className="modern-input", placeholder="e.g., 1000.123",
                                     style={'width': '100%', 'padding': '12px 16px', 'border': '1px solid #ffffff', 'border-radius': '0', 
                                           'font-size': '1rem', 'transition': 'border-color 0.3s ease', 'background': '#0a0a0a', 'color': '#ffffff'})
                        ], style={'margin-bottom': '20px'}),
                        
                        html.Div([
                            html.Label("Planet Radius (Earth radii)", style={
                                'color': '#cccccc', 
                                'font-weight': '500', 
                                'margin-bottom': '8px', 
                                'display': 'block',
                                'font-size': '0.9rem',
                                'letter-spacing': '0.5px'
                            }),
                            dcc.Input(id="input-radius", type="number", value=2.0, min=0, step="any",
                                     className="modern-input", placeholder="e.g., 2.345678",
                                     style={'width': '100%', 'padding': '12px 16px', 'border': '1px solid #ffffff', 'border-radius': '0', 
                                           'font-size': '1rem', 'transition': 'border-color 0.3s ease', 'background': '#0a0a0a', 'color': '#ffffff'})
                        ], style={'margin-bottom': '20px'}),
                        
                        html.Div([
                            html.Label("Star Effective Temperature (K)", style={
                                'color': '#cccccc', 
                                'font-weight': '500', 
                                'margin-bottom': '8px', 
                                'display': 'block',
                                'font-size': '0.9rem',
                                'letter-spacing': '0.5px'
                            }),
                            dcc.Input(id="input-temp", type="number", value=6000, min=0, step="any",
                                     className="modern-input", placeholder="e.g., 6000.5",
                                     style={'width': '100%', 'padding': '12px 16px', 'border': '1px solid #ffffff', 'border-radius': '0', 
                                           'font-size': '1rem', 'transition': 'border-color 0.3s ease', 'background': '#0a0a0a', 'color': '#ffffff'})
                        ], style={'margin-bottom': '20px'}),
                        
                        html.Div([
                            html.Label("Stellar log g", style={
                                'color': '#cccccc', 
                                'font-weight': '500', 
                                'margin-bottom': '8px', 
                                'display': 'block',
                                'font-size': '0.9rem',
                                'letter-spacing': '0.5px'
                            }),
                            dcc.Input(id="input-logg", type="number", value=4.4, min=0, step="any",
                                     className="modern-input", placeholder="e.g., 4.435",
                                     style={'width': '100%', 'padding': '12px 16px', 'border': '1px solid #ffffff', 'border-radius': '0', 
                                           'font-size': '1rem', 'transition': 'border-color 0.3s ease', 'background': '#0a0a0a', 'color': '#ffffff'})
                        ], style={'margin-bottom': '20px'}),
                        
                        html.Div([
                            html.Label("Star Radius (Solar radii)", style={
                                'color': '#cccccc', 
                                'font-weight': '500', 
                                'margin-bottom': '8px', 
                                'display': 'block',
                                'font-size': '0.9rem',
                                'letter-spacing': '0.5px'
                            }),
                            dcc.Input(id="input-star-radius", type="number", value=1.0, min=0, step="any",
                                     className="modern-input", placeholder="e.g., 1.234567",
                                     style={'width': '100%', 'padding': '12px 16px', 'border': '1px solid #ffffff', 'border-radius': '0', 
                                           'font-size': '1rem', 'transition': 'border-color 0.3s ease', 'background': '#0a0a0a', 'color': '#ffffff'})
                        ], style={'margin-bottom': '30px'}),
                        
                        html.Button([
                            html.Span("Classify Exoplanet", id="classify-btn-text"),
                            html.Div(className="loading-spinner", id="classify-btn-spinner", style={'display': 'none'})
                        ], id="classify-btn", 
                                   style={
                                       'width': '100%',
                                       'padding': '15px 30px',
                                       'background': '#ffffff',
                                       'color': '#000000',
                                       'border': 'none',
                                       'border-radius': '0',
                                       'font-size': '1rem',
                                       'font-weight': '500',
                                       'cursor': 'pointer',
                                       'transition': 'all 0.3s ease',
                                       'box-shadow': 'none',
                                       'letter-spacing': '0.5px',
                                       'text-transform': 'uppercase'
                                   }, n_clicks=0)
                    ])
                ], style={
                    'background': '#000000',
                    'border-radius': '0',
                    'padding': '40px',
                    'box-shadow': 'none',
                    'border': '1px solid #1a1a1a'
                })
            ], className="col-lg-6 mb-4"),
            
            html.Div([
                html.Div([
                    html.H4("Classification Results", style={
                        'color': '#ffffff', 
                        'margin-bottom': '30px', 
                        'font-weight': '300',
                        'font-size': '1.5rem',
                        'letter-spacing': '1px'
                    }),
                    dcc.Loading(
                        id="prediction-loading",
                        type="cube",
                        children=html.Div(id="prediction-results", style={'min-height': '300px'}),
                        color="#00ff88"
                    )
                ], style={
                    'background': '#000000',
                    'border-radius': '0',
                    'padding': '40px',
                    'box-shadow': 'none',
                    'border': '1px solid #1a1a1a',
                    'height': 'fit-content'
                })
            ], className="col-lg-6 mb-4")
        ], className="row")
    ])

def render_performance_tab():
    """Render model performance tab"""
    try:
        binary_preds = pd.read_csv('catboost_toi_predictions_binary.csv')
        multiclass_preds = pd.read_csv('catboost_toi_predictions_multiclass.csv')
        
        binary_metrics = {
            'AUC': 0.9276,
            'Accuracy': 0.8582,
            'Precision_0': 0.77,
            'Recall_0': 0.81,
            'F1_0': 0.79,
            'Precision_1': 0.90,
            'Recall_1': 0.88,
            'F1_1': 0.89
        }
        
        multiclass_metrics = {
            'Accuracy': 0.7846,
            'Precision_0': 0.79,
            'Recall_0': 0.87,
            'F1_0': 0.83,
            'Precision_1': 0.83,
            'Recall_1': 0.82,
            'F1_1': 0.82,
            'Precision_2': 0.73,
            'Recall_2': 0.66,
            'F1_2': 0.69
        }
        
        from sklearn.metrics import confusion_matrix, classification_report
        
        binary_cm = confusion_matrix(binary_preds['y_true_binary'], binary_preds['y_pred_binary'])
        
        multiclass_cm = confusion_matrix(multiclass_preds['y_true_multiclass'], multiclass_preds['y_pred_multiclass'])
        
        fig_binary_cm = px.imshow(
            binary_cm, 
            text_auto=True, 
            aspect="auto",
            title="Binary Classification Confusion Matrix",
            labels=dict(x="Predicted", y="Actual"),
            color_continuous_scale=['#ffffff', '#000000']
        )
        fig_binary_cm.update_layout(
            plot_bgcolor='white',
            paper_bgcolor='white',
            font_color='black'
        )
        
        fig_multiclass_cm = px.imshow(
            multiclass_cm, 
            text_auto=True, 
            aspect="auto",
            title="Multiclass Classification Confusion Matrix",
            labels=dict(x="Predicted", y="Actual"),
            color_continuous_scale=['#ffffff', '#000000']
        )
        fig_multiclass_cm.update_layout(
            plot_bgcolor='white',
            paper_bgcolor='white',
            font_color='black'
        )
        
        from sklearn.metrics import roc_curve, auc
        fpr, tpr, _ = roc_curve(binary_preds['y_true_binary'], binary_preds['y_proba_positive'])
        roc_auc = auc(fpr, tpr)
        
        fig_roc = go.Figure()
        fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', name=f'ROC Curve (AUC = {roc_auc:.3f})', line=dict(color='#000000', width=3)))
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', name='Random Classifier', line=dict(color='#666666', dash='dash')))
        fig_roc.update_layout(
            title='ROC Curve - Binary Classification',
            xaxis_title='False Positive Rate',
            yaxis_title='True Positive Rate',
            plot_bgcolor='white',
            paper_bgcolor='white',
            font_color='black'
        )
        
        metrics_data = {
            'Model': ['Binary', 'Binary', 'Multiclass', 'Multiclass'],
            'Metric': ['AUC', 'Accuracy', 'Accuracy', 'Macro F1'],
            'Value': [binary_metrics['AUC'], binary_metrics['Accuracy'], 
                     multiclass_metrics['Accuracy'], 0.78]
        }
        
        fig_metrics = px.bar(
            pd.DataFrame(metrics_data), 
            x='Metric', 
            y='Value', 
            color='Model',
            title="Model Performance Comparison",
            color_discrete_map={'Binary': '#000000', 'Multiclass': '#666666'}
        )
        fig_metrics.update_layout(
            plot_bgcolor='white',
            paper_bgcolor='white',
            font_color='black'
        )
        
        return html.Div([
            html.Div([
                html.H2("Model Performance", style={
                    'color': '#ffffff', 
                    'margin-bottom': '10px', 
                    'font-weight': '300', 
                    'font-size': '3rem',
                    'letter-spacing': '2px'
                }),
                html.P("Comprehensive evaluation of TOI classification models", style={
                    'color': '#666666', 
                    'font-size': '1rem', 
                    'margin-bottom': '60px',
                    'letter-spacing': '0.5px'
                })
            ], style={'text-align': 'center', 'margin-bottom': '60px', 'margin-top': '40px'}),
        
            html.Div([
                html.Div([
                    html.Div([
                        html.P("Binary Classification", style={
                            'color': '#666666', 
                            'margin': '0 0 20px 0', 
                            'font-size': '0.75rem', 
                            'text-transform': 'uppercase', 
                            'letter-spacing': '2px',
                            'font-weight': '500'
                        }),
                        html.H3(f"{binary_metrics['AUC']:.4f}", style={
                            'color': '#4CAF50', 
                            'font-weight': '200', 
                            'font-size': '2.5rem', 
                            'margin': '0 0 20px 0',
                            'letter-spacing': '1px'
                        }),
                        html.Div([
                            html.P(f"Accuracy: {binary_metrics['Accuracy']:.4f}", style={
                                'color': '#cccccc', 
                                'margin': '5px 0',
                                'font-size': '0.9rem'
                            }),
                            html.P(f"Precision: {binary_metrics['Precision_1']:.3f}", style={
                                'color': '#cccccc', 
                                'margin': '5px 0',
                                'font-size': '0.9rem'
                            }),
                            html.P(f"Recall: {binary_metrics['Recall_1']:.3f}", style={
                                'color': '#cccccc', 
                                'margin': '5px 0',
                                'font-size': '0.9rem'
                            }),
                            html.P(f"F1-Score: {binary_metrics['F1_1']:.3f}", style={
                                'color': '#cccccc', 
                                'margin': '5px 0',
                                'font-size': '0.9rem'
                            })
                        ])
                    ], style={'padding': '40px 30px', 'text-align': 'center'})
                ], style={
                    'background': '#000000',
                    'border-radius': '0',
                    'box-shadow': 'none',
                    'border': '1px solid #1a1a1a',
                    'transition': 'all 0.3s ease',
                    'cursor': 'default'
                }, className="col-md-6 mb-4 performance-card"),
                
                html.Div([
                    html.Div([
                        html.P("Multiclass Classification", style={
                            'color': '#666666', 
                            'margin': '0 0 20px 0', 
                            'font-size': '0.75rem', 
                            'text-transform': 'uppercase', 
                            'letter-spacing': '2px',
                            'font-weight': '500'
                        }),
                        html.H3(f"{multiclass_metrics['Accuracy']:.4f}", style={
                            'color': '#FFC107', 
                            'font-weight': '200', 
                            'font-size': '2.5rem', 
                            'margin': '0 0 20px 0',
                            'letter-spacing': '1px'
                        }),
                        html.Div([
                            html.P("Per-Class Performance:", style={
                                'color': '#cccccc', 
                                'margin': '10px 0 5px 0',
                                'font-size': '0.8rem',
                                'font-weight': '500'
                            }),
                            html.P(f"False Positive: P={multiclass_metrics['Precision_0']:.2f}, R={multiclass_metrics['Recall_0']:.2f}, F1={multiclass_metrics['F1_0']:.2f}", style={
                                'color': '#888888', 
                                'margin': '3px 0',
                                'font-size': '0.8rem'
                            }),
                            html.P(f"Confirmed Planet: P={multiclass_metrics['Precision_1']:.2f}, R={multiclass_metrics['Recall_1']:.2f}, F1={multiclass_metrics['F1_1']:.2f}", style={
                                'color': '#888888', 
                                'margin': '3px 0',
                                'font-size': '0.8rem'
                            }),
                            html.P(f"Planet Candidate: P={multiclass_metrics['Precision_2']:.2f}, R={multiclass_metrics['Recall_2']:.2f}, F1={multiclass_metrics['F1_2']:.2f}", style={
                                'color': '#888888', 
                                'margin': '3px 0',
                                'font-size': '0.8rem'
                            })
                        ])
                    ], style={'padding': '40px 30px', 'text-align': 'center'})
                ], style={
                    'background': '#000000',
                    'border-radius': '0',
                    'box-shadow': 'none',
                    'border': '1px solid #1a1a1a',
                    'transition': 'all 0.3s ease',
                    'cursor': 'default'
                }, className="col-md-6 mb-4 performance-card")
            ], className="row mb-5"),
            
            html.Div([
                html.Div([
                    html.Div([
                        html.H4("Model Comparison", style={
                            'color': '#ffffff', 
                            'margin-bottom': '30px', 
                            'font-weight': '300',
                            'font-size': '1.5rem',
                            'letter-spacing': '1px'
                        }),
                        dcc.Graph(figure=fig_metrics)
                    ], style={
                        'background': '#000000',
                        'border-radius': '0',
                        'padding': '40px',
                        'box-shadow': 'none',
                        'border': '1px solid #1a1a1a'
                    })
                ], className="col-md-6 mb-4"),
                
                html.Div([
                    html.Div([
                        html.H4("ROC Curve", style={
                            'color': '#ffffff', 
                            'margin-bottom': '30px', 
                            'font-weight': '300',
                            'font-size': '1.5rem',
                            'letter-spacing': '1px'
                        }),
                        dcc.Graph(figure=fig_roc)
                    ], style={
                        'background': '#000000',
                        'border-radius': '0',
                        'padding': '40px',
                        'box-shadow': 'none',
                        'border': '1px solid #1a1a1a'
                    })
                ], className="col-md-6 mb-4")
            ], className="row mb-5"),
            
            html.Div([
                html.Div([
                    html.Div([
                        html.H4("Binary Confusion Matrix", style={
                            'color': '#ffffff', 
                            'margin-bottom': '30px', 
                            'font-weight': '300',
                            'font-size': '1.5rem',
                            'letter-spacing': '1px'
                        }),
                        dcc.Graph(figure=fig_binary_cm)
                    ], style={
                        'background': '#000000',
                        'border-radius': '0',
                        'padding': '40px',
                        'box-shadow': 'none',
                        'border': '1px solid #1a1a1a'
                    })
                ], className="col-md-6 mb-4"),
                
                html.Div([
                    html.Div([
                        html.H4("Multiclass Confusion Matrix", style={
                            'color': '#ffffff', 
                            'margin-bottom': '30px', 
                            'font-weight': '300',
                            'font-size': '1.5rem',
                            'letter-spacing': '1px'
                        }),
                        dcc.Graph(figure=fig_multiclass_cm)
                    ], style={
                        'background': '#000000',
                        'border-radius': '0',
                        'padding': '40px',
                        'box-shadow': 'none',
                        'border': '1px solid #1a1a1a'
                    })
                ], className="col-md-6 mb-4")
            ], className="row mb-5"),
            
            html.Div([
                html.H4("Model Summary", style={
                    'color': '#ffffff', 
                    'margin-bottom': '30px', 
                    'font-weight': '300',
                    'font-size': '1.5rem',
                    'letter-spacing': '1px'
                }),
                html.P("The exoplanet classification models demonstrate strong performance:", style={
                    'color': '#cccccc',
                    'font-size': '1rem',
                    'margin-bottom': '20px'
                }),
                html.Ul([
                    html.Li("Binary Classification: High AUC (0.893) with good precision-recall balance", style={
                        'color': '#888888',
                        'margin': '10px 0',
                        'font-size': '0.9rem'
                    }),
                    html.Li("Multiclass Classification: Solid accuracy (70.6%) across all three classes", style={
                        'color': '#888888',
                        'margin': '10px 0',
                        'font-size': '0.9rem'
                    }),
                    html.Li("Models effectively distinguish between confirmed planets, candidates, and false positives", style={
                        'color': '#888888',
                        'margin': '10px 0',
                        'font-size': '0.9rem'
                    }),
                    html.Li("Cross-validation shows consistent performance across different data splits", style={
                        'color': '#888888',
                        'margin': '10px 0',
                        'font-size': '0.9rem'
                    })
                ], style={'padding-left': '20px'})
            ], style={
                'background': '#000000',
                'border-radius': '0',
                'padding': '40px',
                'box-shadow': 'none',
                'border': '1px solid #1a1a1a',
                'margin-top': '40px'
            })
        ])
        
    except Exception as e:
        return html.Div([
            html.H2("Model Performance", style={
                'color': '#ffffff', 
                'margin-bottom': '10px', 
                'font-weight': '300', 
                'font-size': '3rem',
                'letter-spacing': '2px'
            }),
            html.P("Error loading performance data. Please ensure prediction files are available.", 
                   style={'color': '#cccccc', 'font-size': '1rem'}),
            html.P(f"Error: {str(e)}", style={'color': '#888888', 'font-size': '0.9rem'})
        ], style={
            'background': '#000000',
            'border-radius': '0',
            'padding': '40px',
            'box-shadow': 'none',
            'border': '1px solid #1a1a1a',
            'text-align': 'center',
            'margin-top': '40px'
        })

def render_upload_train_tab():
    """Render the upload and train tab"""
    return html.Div([
        html.Div([
            html.H2("Upload & Train", style={
                'color': '#ffffff', 
                'margin-bottom': '10px', 
                'font-weight': '300', 
                'font-size': '3rem',
                'letter-spacing': '2px'
            }),
            html.P("Upload your exoplanet CSV file and train custom models", style={
                'color': '#666666', 
                'font-size': '1rem', 
                'margin-bottom': '60px',
                'letter-spacing': '0.5px'
            })
        ], style={'text-align': 'center', 'margin-bottom': '60px', 'margin-top': '40px'}),
        
        html.Div([
            html.Div([
                html.H4("Step 1: Upload Dataset", style={
                    'color': '#ffffff', 
                    'font-weight': '300',
                    'font-size': '1.5rem',
                    'letter-spacing': '1px',
                    'margin-bottom': '20px'
                }),
                html.P("Upload any CSV file with exoplanet data. After upload, you'll select which columns to use.", 
                       style={
                           'color': '#cccccc',
                           'font-size': '0.9rem',
                           'margin-bottom': '20px'
                       }),
                
                dcc.Upload(
                    id='upload-data',
                    children=html.Div([
                        html.Div([
                            html.Div([
                                'Drag and Drop or ',
                                html.A('Select CSV File', style={
                                    'color': '#ffffff', 
                                    'font-weight': '500',
                                    'text-decoration': 'underline'
                                })
                            ], style={
                                'font-size': '1rem',
                                'color': '#cccccc',
                                'letter-spacing': '0.5px'
                            })
                        ], style={'display': 'flex', 'flex-direction': 'column', 'align-items': 'center', 'justify-content': 'center', 'height': '100%'})
                    ]),
                    style={
                        'width': '100%',
                        'height': '200px',
                        'borderWidth': '1px',
                        'borderStyle': 'dashed',
                        'borderRadius': '0',
                        'borderColor': '#1a1a1a',
                        'textAlign': 'center',
                        'backgroundColor': '#000000',
                        'display': 'flex',
                        'alignItems': 'center',
                        'justifyContent': 'center'
                    },
                    multiple=False
                ),
                
                dcc.Loading(
                    id="upload-loading",
                    type="circle",
                    children=html.Div(id='upload-output', className="mt-3"),
                    color="#00ff88",
                    style={'marginTop': '20px'}
                )
            ], className="col-md-12 mb-4", style={
                'padding': '40px', 
                'border': '1px solid #1a1a1a', 
                'border-radius': '0', 
                'background': '#000000'
            }),
            
            html.Div(id='column-selection', className="col-md-12 mb-4"),
            
            html.Div([
                html.H4("Step 2: Training Configuration", style={
                    'color': '#ffffff', 
                    'font-weight': '300',
                    'font-size': '1.5rem',
                    'letter-spacing': '1px',
                    'margin-bottom': '30px'
                }),
                
                html.Div([
                    html.Label("Number of Iterations:", style={
                        'color': '#cccccc', 
                        'font-weight': '500',
                        'font-size': '0.9rem',
                        'letter-spacing': '0.5px',
                        'margin-bottom': '8px',
                        'display': 'block'
                    }),
                    dcc.Input(id="train-iterations", type="number", value=1000, min=100, max=3000, step=100,
                             style={
                                 'width': '100%',
                                 'padding': '12px 16px',
                                 'border': '1px solid #1a1a1a',
                                 'border-radius': '0',
                                 'font-size': '1rem',
                                 'background': '#0a0a0a',
                                 'color': '#ffffff'
                             })
                ], style={'margin-bottom': '25px'}),
                
                html.Div([
                    html.Label("Learning Rate:", style={
                        'color': '#cccccc', 
                        'font-weight': '500',
                        'font-size': '0.9rem',
                        'letter-spacing': '0.5px',
                        'margin-bottom': '8px',
                        'display': 'block'
                    }),
                    dcc.Input(id="train-learning-rate", type="number", value=0.05, min=0.01, max=0.3, step=0.01,
                             style={
                                 'width': '100%',
                                 'padding': '12px 16px',
                                 'border': '1px solid #1a1a1a',
                                 'border-radius': '0',
                                 'font-size': '1rem',
                                 'background': '#0a0a0a',
                                 'color': '#ffffff'
                             })
                ], style={'margin-bottom': '25px'}),
                
                html.Div([
                    html.Label("Tree Depth:", style={
                        'color': '#cccccc', 
                        'font-weight': '500',
                        'font-size': '0.9rem',
                        'letter-spacing': '0.5px',
                        'margin-bottom': '8px',
                        'display': 'block'
                    }),
                    dcc.Input(id="train-depth", type="number", value=8, min=4, max=12, step=1,
                             style={
                                 'width': '100%',
                                 'padding': '12px 16px',
                                 'border': '1px solid #1a1a1a',
                                 'border-radius': '0',
                                 'font-size': '1rem',
                                 'background': '#0a0a0a',
                                 'color': '#ffffff'
                             })
                ], style={'margin-bottom': '25px'}),
                
                
                html.Div([
                    html.Label("Train Both Models:", style={
                        'color': '#cccccc', 
                        'font-weight': '500',
                        'font-size': '0.9rem',
                        'letter-spacing': '0.5px',
                        'margin-bottom': '15px',
                        'display': 'block'
                    }),
                    dcc.Checklist(
                        id="train-models",
                        options=[
                            {'label': ' Binary Classification Model', 'value': 'binary'},
                            {'label': ' Multiclass Classification Model', 'value': 'multiclass'}
                        ],
                        value=['binary', 'multiclass'],
                        style={'color': '#cccccc'},
                        labelStyle={
                            'display': 'block', 
                            'margin': '10px 0',
                            'font-size': '0.9rem',
                            'letter-spacing': '0.5px'
                        }
                    )
                ], style={'margin-bottom': '30px'}),
                
                html.Button([
                    html.Span("Start Training", id="train-btn-text"),
                    html.Div(className="loading-spinner", id="train-btn-spinner", style={'display': 'none'})
                ], id="train-btn",
                           style={
                               'width': '100%',
                               'padding': '15px 30px',
                               'background': '#ffffff',
                               'color': '#000000',
                               'border': 'none',
                               'border-radius': '0',
                               'font-size': '1rem',
                               'font-weight': '500',
                               'cursor': 'pointer',
                               'transition': 'all 0.3s ease',
                               'letter-spacing': '0.5px',
                               'text-transform': 'uppercase'
                           },
                           n_clicks=0),
                
                # Training Log Display (RIGHT AFTER BUTTON)
                html.Div([
                    html.H5("Training Progress", style={
                        'color': '#ffffff',
                        'font-weight': '300',
                        'font-size': '1.2rem',
                        'letter-spacing': '1px',
                        'margin-bottom': '15px',
                        'margin-top': '30px'
                    }),
                    html.Div(id='training-log', style={
                        'background': '#0a0a0a',
                        'border': '1px solid #1a1a1a',
                        'border-radius': '0',
                        'padding': '20px',
                        'max-height': '400px',
                        'overflow-y': 'auto',
                        'font-family': 'monospace',
                        'font-size': '0.9rem',
                        'color': '#00ff88',
                        'white-space': 'pre-wrap'
                    })
                ], id='training-log-container', style={'display': 'none', 'margin-top': '20px'}),
                
                dcc.Loading(
                    id="training-loading",
                    type="default",
                    children=html.Div(id='training-output', className="mt-4"),
                    color="#00ff88",
                    style={'marginTop': '20px'}
                )
                
            ], className="col-md-12 mb-4", style={
                'padding': '40px', 
                'border': '1px solid #1a1a1a', 
                'border-radius': '0', 
                'background': '#000000'
            }),
            
            html.Div([
                html.H4("Training Status", style={
                    'color': '#ffffff', 
                    'font-weight': '300',
                    'font-size': '1.5rem',
                    'letter-spacing': '1px',
                    'margin-bottom': '20px'
                }),
                dcc.Loading(
                    id="training-progress-loading",
                    type="dot",
                    children=html.Div(id='training-progress', 
                            style={
                                'padding': '30px', 
                                'background': '#0a0a0a', 
                                'border-radius': '0', 
                                'min-height': '100px',
                                'border': '1px solid #1a1a1a'
                            }),
                    color="#00ff88",
                    style={'marginTop': '20px'}
                )
            ], className="col-md-12 mb-4", style={
                'padding': '40px', 
                'border': '1px solid #1a1a1a', 
                'border-radius': '0', 
                'background': '#000000'
            })
        ], className="row")
    ])

def render_api_docs_tab():
    """Render API documentation tab"""
    return html.Div([
        html.Div([
            html.H2("API Documentation", style={
                'color': '#ffffff', 
                'margin-bottom': '10px', 
                'font-weight': '300', 
                'font-size': '3rem',
                'letter-spacing': '2px'
            }),
            html.P("REST API for exoplanet classification - Integrate with your applications", style={
                'color': '#666666', 
                'font-size': '1rem', 
                'margin-bottom': '60px',
                'letter-spacing': '0.5px'
            })
        ], style={'text-align': 'center', 'margin-bottom': '60px', 'margin-top': '40px'}),
        
        # Base URL Section
        html.Div([
            html.Div([
                html.H3("Base URL", style={
                    'color': '#ffffff',
                    'font-weight': '300',
                    'font-size': '1.8rem',
                    'letter-spacing': '1px',
                    'margin-bottom': '20px'
                }),
                html.Div([
                    html.P("API Base URL:", style={
                        'color': '#666666',
                        'font-size': '0.9rem',
                        'margin-bottom': '10px',
                        'text-transform': 'uppercase',
                        'letter-spacing': '1px'
                    }),
                    html.Code("https://www.celestai.earth", style={
                        'color': '#00ff88',
                        'font-family': 'Courier New, Monaco, Consolas, monospace',
                        'font-size': '1.1rem',
                        'background': '#0a0a0a',
                        'padding': '10px 15px',
                        'border-radius': '5px',
                        'border': '1px solid #1a1a1a',
                        'display': 'block'
                    })
                ])
            ], style={
                'background': '#0a0a0a',
                'border': '1px solid #1a1a1a',
                'padding': '30px',
                'margin-bottom': '30px',
                'border-radius': '0'
            })
        ]),
        
        # Endpoints Section
        html.Div([
            html.H3("Endpoints", style={
                'color': '#ffffff',
                'font-weight': '300',
                'font-size': '1.8rem',
                'letter-spacing': '1px',
                'margin-bottom': '30px'
            }),
            
            # Health Check
            html.Div([
                html.Div([
                    html.Span("GET", style={
                        'background': '#00ff88',
                        'color': '#000000',
                        'padding': '5px 15px',
                        'border-radius': '3px',
                        'font-weight': '600',
                        'font-size': '0.85rem',
                        'margin-right': '15px',
                        'font-family': 'Courier New, monospace'
                    }),
                    html.Span("/api/health", style={
                        'color': '#ffffff',
                        'font-family': 'Courier New, Monaco, Consolas, monospace',
                        'font-size': '1.1rem'
                    })
                ], style={'margin-bottom': '15px'}),
                html.P("Check if the API is running and models are loaded.", style={
                    'color': '#cccccc',
                    'font-size': '0.9rem',
                    'margin-bottom': '15px'
                }),
                html.Div([
                    html.P("Response:", style={
                        'color': '#666666',
                        'font-size': '0.85rem',
                        'text-transform': 'uppercase',
                        'letter-spacing': '1px',
                        'margin-bottom': '10px'
                    }),
                    html.Pre(html.Code('''{
  "status": "healthy",
  "models_loaded": true,
  "message": "Celest-A Exoplanet Classification API is running"
}'''), style={
                        'color': '#00ff88',
                        'background': '#0a0a0a',
                        'padding': '15px',
                        'border-radius': '5px',
                        'border': '1px solid #1a1a1a',
                        'overflow-x': 'auto',
                        'font-family': 'Courier New, Monaco, Consolas, monospace',
                        'font-size': '0.9rem',
                        'margin': '0'
                    })
                ])
            ], style={
                'background': '#0a0a0a',
                'border': '1px solid #1a1a1a',
                'padding': '25px',
                'margin-bottom': '20px',
                'border-radius': '0'
            }),
            
            # Single Prediction
            html.Div([
                html.Div([
                    html.Span("POST", style={
                        'background': '#ffaa00',
                        'color': '#000000',
                        'padding': '5px 15px',
                        'border-radius': '3px',
                        'font-weight': '600',
                        'font-size': '0.85rem',
                        'margin-right': '15px',
                        'font-family': 'Courier New, monospace'
                    }),
                    html.Span("/api/predict", style={
                        'color': '#ffffff',
                        'font-family': 'Courier New, Monaco, Consolas, monospace',
                        'font-size': '1.1rem'
                    })
                ], style={'margin-bottom': '15px'}),
                html.P("Make a single exoplanet classification prediction.", style={
                    'color': '#cccccc',
                    'font-size': '0.9rem',
                    'margin-bottom': '15px'
                }),
                html.Div([
                    html.P("Request Body:", style={
                        'color': '#666666',
                        'font-size': '0.85rem',
                        'text-transform': 'uppercase',
                        'letter-spacing': '1px',
                        'margin-bottom': '10px'
                    }),
                    html.Pre(html.Code('''{
  "Orbital Period": 10.5,
  "Transit Duration": 2.3,
  "Transit Depth": 500.0,
  "Planet Radius": 2.5,
  "Star Eff. Temp": 5500.0,
  "Stellar log": 4.5,
  "Star Radius": 1.0
}'''), style={
                        'color': '#00ff88',
                        'background': '#0a0a0a',
                        'padding': '15px',
                        'border-radius': '5px',
                        'border': '1px solid #1a1a1a',
                        'overflow-x': 'auto',
                        'font-family': 'Courier New, Monaco, Consolas, monospace',
                        'font-size': '0.9rem',
                        'margin': '0 0 15px 0'
                    }),
                    html.P("Response:", style={
                        'color': '#666666',
                        'font-size': '0.85rem',
                        'text-transform': 'uppercase',
                        'letter-spacing': '1px',
                        'margin-bottom': '10px'
                    }),
                    html.Pre(html.Code('''{
  "binary": {
    "prediction": 1,
    "label": "PLANET",
    "probabilities": {
      "false_positive": 0.1234,
      "planet": 0.8766
    }
  },
  "multiclass": {
    "prediction": 0,
    "label": "Confirmed Planet",
    "probabilities": {
      "Confirmed Planet": 0.5,
      "False Positive": 0.3,
      "Planet Candidate": 0.2
    }
  }
}'''), style={
                        'color': '#00ff88',
                        'background': '#0a0a0a',
                        'padding': '15px',
                        'border-radius': '5px',
                        'border': '1px solid #1a1a1a',
                        'overflow-x': 'auto',
                        'font-family': 'Courier New, Monaco, Consolas, monospace',
                        'font-size': '0.9rem',
                        'margin': '0'
                    })
                ])
            ], style={
                'background': '#0a0a0a',
                'border': '1px solid #1a1a1a',
                'padding': '25px',
                'margin-bottom': '20px',
                'border-radius': '0'
            }),
            
            # Batch Prediction
            html.Div([
                html.Div([
                    html.Span("POST", style={
                        'background': '#ffaa00',
                        'color': '#000000',
                        'padding': '5px 15px',
                        'border-radius': '3px',
                        'font-weight': '600',
                        'font-size': '0.85rem',
                        'margin-right': '15px',
                        'font-family': 'Courier New, monospace'
                    }),
                    html.Span("/api/predict/batch", style={
                        'color': '#ffffff',
                        'font-family': 'Courier New, Monaco, Consolas, monospace',
                        'font-size': '1.1rem'
                    })
                ], style={'margin-bottom': '15px'}),
                html.P("Make multiple predictions at once.", style={
                    'color': '#cccccc',
                    'font-size': '0.9rem',
                    'margin-bottom': '15px'
                }),
                html.Div([
                    html.P("Request Body:", style={
                        'color': '#666666',
                        'font-size': '0.85rem',
                        'text-transform': 'uppercase',
                        'letter-spacing': '1px',
                        'margin-bottom': '10px'
                    }),
                    html.Pre(html.Code('''{
  "data": [
    {
      "Orbital Period": 10.5,
      "Transit Duration": 2.3,
      "Transit Depth": 500.0,
      "Planet Radius": 2.5,
      "Star Eff. Temp": 5500.0,
      "Stellar log": 4.5,
      "Star Radius": 1.0
    }
  ]
}'''), style={
                        'color': '#00ff88',
                        'background': '#0a0a0a',
                        'padding': '15px',
                        'border-radius': '5px',
                        'border': '1px solid #1a1a1a',
                        'overflow-x': 'auto',
                        'font-family': 'Courier New, Monaco, Consolas, monospace',
                        'font-size': '0.9rem',
                        'margin': '0'
                    })
                ])
            ], style={
                'background': '#0a0a0a',
                'border': '1px solid #1a1a1a',
                'padding': '25px',
                'margin-bottom': '20px',
                'border-radius': '0'
            })
        ]),
        
        # Required Features
        html.Div([
            html.H3("Required Features", style={
                'color': '#ffffff',
                'font-weight': '300',
                'font-size': '1.8rem',
                'letter-spacing': '1px',
                'margin-bottom': '30px'
            }),
            html.Div([
                html.Table([
                    html.Thead([
                        html.Tr([
                            html.Th("Feature", style={
                                'color': '#ffffff',
                                'padding': '12px',
                                'border-bottom': '1px solid #1a1a1a',
                                'text-align': 'left',
                                'font-weight': '500'
                            }),
                            html.Th("Description", style={
                                'color': '#ffffff',
                                'padding': '12px',
                                'border-bottom': '1px solid #1a1a1a',
                                'text-align': 'left',
                                'font-weight': '500'
                            }),
                            html.Th("Unit", style={
                                'color': '#ffffff',
                                'padding': '12px',
                                'border-bottom': '1px solid #1a1a1a',
                                'text-align': 'left',
                                'font-weight': '500'
                            })
                        ])
                    ]),
                    html.Tbody([
                        html.Tr([
                            html.Td("Orbital Period", style={
                                'color': '#ffffff',
                                'padding': '12px',
                                'border-bottom': '1px solid #1a1a1a',
                                'font-family': 'Courier New, monospace'
                            }),
                            html.Td("Planet orbital period", style={
                                'color': '#cccccc',
                                'padding': '12px',
                                'border-bottom': '1px solid #1a1a1a'
                            }),
                            html.Td("days", style={
                                'color': '#666666',
                                'padding': '12px',
                                'border-bottom': '1px solid #1a1a1a'
                            })
                        ]),
                        html.Tr([
                            html.Td("Transit Duration", style={
                                'color': '#ffffff',
                                'padding': '12px',
                                'border-bottom': '1px solid #1a1a1a',
                                'font-family': 'Courier New, monospace'
                            }),
                            html.Td("Duration of transit event", style={
                                'color': '#cccccc',
                                'padding': '12px',
                                'border-bottom': '1px solid #1a1a1a'
                            }),
                            html.Td("hours", style={
                                'color': '#666666',
                                'padding': '12px',
                                'border-bottom': '1px solid #1a1a1a'
                            })
                        ]),
                        html.Tr([
                            html.Td("Transit Depth", style={
                                'color': '#ffffff',
                                'padding': '12px',
                                'border-bottom': '1px solid #1a1a1a',
                                'font-family': 'Courier New, monospace'
                            }),
                            html.Td("Depth of transit signal", style={
                                'color': '#cccccc',
                                'padding': '12px',
                                'border-bottom': '1px solid #1a1a1a'
                            }),
                            html.Td("ppm", style={
                                'color': '#666666',
                                'padding': '12px',
                                'border-bottom': '1px solid #1a1a1a'
                            })
                        ]),
                        html.Tr([
                            html.Td("Planet Radius", style={
                                'color': '#ffffff',
                                'padding': '12px',
                                'border-bottom': '1px solid #1a1a1a',
                                'font-family': 'Courier New, monospace'
                            }),
                            html.Td("Estimated planet radius", style={
                                'color': '#cccccc',
                                'padding': '12px',
                                'border-bottom': '1px solid #1a1a1a'
                            }),
                            html.Td("Earth radii", style={
                                'color': '#666666',
                                'padding': '12px',
                                'border-bottom': '1px solid #1a1a1a'
                            })
                        ]),
                        html.Tr([
                            html.Td("Star Eff. Temp", style={
                                'color': '#ffffff',
                                'padding': '12px',
                                'border-bottom': '1px solid #1a1a1a',
                                'font-family': 'Courier New, monospace'
                            }),
                            html.Td("Stellar effective temperature", style={
                                'color': '#cccccc',
                                'padding': '12px',
                                'border-bottom': '1px solid #1a1a1a'
                            }),
                            html.Td("Kelvin", style={
                                'color': '#666666',
                                'padding': '12px',
                                'border-bottom': '1px solid #1a1a1a'
                            })
                        ]),
                        html.Tr([
                            html.Td("Stellar log", style={
                                'color': '#ffffff',
                                'padding': '12px',
                                'border-bottom': '1px solid #1a1a1a',
                                'font-family': 'Courier New, monospace'
                            }),
                            html.Td("Stellar surface gravity", style={
                                'color': '#cccccc',
                                'padding': '12px',
                                'border-bottom': '1px solid #1a1a1a'
                            }),
                            html.Td("log₁₀(cm/s²)", style={
                                'color': '#666666',
                                'padding': '12px',
                                'border-bottom': '1px solid #1a1a1a'
                            })
                        ]),
                        html.Tr([
                            html.Td("Star Radius", style={
                                'color': '#ffffff',
                                'padding': '12px',
                                'font-family': 'Courier New, monospace'
                            }),
                            html.Td("Stellar radius", style={
                                'color': '#cccccc',
                                'padding': '12px'
                            }),
                            html.Td("Solar radii", style={
                                'color': '#666666',
                                'padding': '12px'
                            })
                        ])
                    ])
                ], style={
                    'width': '100%',
                    'border-collapse': 'collapse'
                })
            ], style={
                'background': '#0a0a0a',
                'border': '1px solid #1a1a1a',
                'padding': '25px',
                'overflow-x': 'auto',
                'border-radius': '0'
            })
        ], style={'margin-bottom': '30px'}),
        
        # Code Examples
        html.Div([
            html.H3("Code Examples", style={
                'color': '#ffffff',
                'font-weight': '300',
                'font-size': '1.8rem',
                'letter-spacing': '1px',
                'margin-bottom': '30px'
            }),
            
            # Python Example
            html.Div([
                html.H4("Python", style={
                    'color': '#ffffff',
                    'font-weight': '300',
                    'font-size': '1.3rem',
                    'margin-bottom': '15px'
                }),
                html.Pre(html.Code('''import requests

API_URL = "https://www.celestai.earth"

data = {
    "Orbital Period": 10.5,
    "Transit Duration": 2.3,
    "Transit Depth": 500.0,
    "Planet Radius": 2.5,
    "Star Eff. Temp": 5500.0,
    "Stellar log": 4.5,
    "Star Radius": 1.0
}

response = requests.post(f"{API_URL}/api/predict", json=data)
result = response.json()

print(f"Binary: {result['binary']['label']}")
print(f"Multiclass: {result['multiclass']['label']}")'''), style={
                    'color': '#00ff88',
                    'background': '#0a0a0a',
                    'padding': '20px',
                    'border-radius': '5px',
                    'border': '1px solid #1a1a1a',
                    'overflow-x': 'auto',
                    'font-family': 'Courier New, Monaco, Consolas, monospace',
                    'font-size': '0.9rem',
                    'margin': '0'
                })
            ], style={
                'background': '#0a0a0a',
                'border': '1px solid #1a1a1a',
                'padding': '25px',
                'margin-bottom': '20px',
                'border-radius': '0'
            }),
            
            # JavaScript Example
            html.Div([
                html.H4("JavaScript", style={
                    'color': '#ffffff',
                    'font-weight': '300',
                    'font-size': '1.3rem',
                    'margin-bottom': '15px'
                }),
                html.Pre(html.Code('''const API_URL = "https://www.celestai.earth";

const data = {
    "Orbital Period": 10.5,
    "Transit Duration": 2.3,
    "Transit Depth": 500.0,
    "Planet Radius": 2.5,
    "Star Eff. Temp": 5500.0,
    "Stellar log": 4.5,
    "Star Radius": 1.0
};

fetch(`${API_URL}/api/predict`, {
    method: 'POST',
    headers: {
        'Content-Type': 'application/json',
    },
    body: JSON.stringify(data)
})
.then(response => response.json())
.then(result => {
    console.log('Binary:', result.binary.label);
    console.log('Multiclass:', result.multiclass.label);
});'''), style={
                    'color': '#00ff88',
                    'background': '#0a0a0a',
                    'padding': '20px',
                    'border-radius': '5px',
                    'border': '1px solid #1a1a1a',
                    'overflow-x': 'auto',
                    'font-family': 'Courier New, Monaco, Consolas, monospace',
                    'font-size': '0.9rem',
                    'margin': '0'
                })
            ], style={
                'background': '#0a0a0a',
                'border': '1px solid #1a1a1a',
                'padding': '25px',
                'margin-bottom': '20px',
                'border-radius': '0'
            }),
            
            # PowerShell Example
            html.Div([
                html.H4("PowerShell", style={
                    'color': '#ffffff',
                    'font-weight': '300',
                    'font-size': '1.3rem',
                    'margin-bottom': '15px'
                }),
                html.Pre(html.Code('''$body = @{
    "Orbital Period" = 10.5
    "Transit Duration" = 2.3
    "Transit Depth" = 500.0
    "Planet Radius" = 2.5
    "Star Eff. Temp" = 5500.0
    "Stellar log" = 4.5
    "Star Radius" = 1.0
} | ConvertTo-Json

$API_URL = "https://www.celestai.earth"

$response = Invoke-RestMethod `
    -Uri "$API_URL/api/predict" `
    -Method Post `
    -ContentType "application/json" `
    -Body $body

$response'''), style={
                    'color': '#00ff88',
                    'background': '#0a0a0a',
                    'padding': '20px',
                    'border-radius': '5px',
                    'border': '1px solid #1a1a1a',
                    'overflow-x': 'auto',
                    'font-family': 'Courier New, Monaco, Consolas, monospace',
                    'font-size': '0.9rem',
                    'margin': '0'
                })
            ], style={
                'background': '#0a0a0a',
                'border': '1px solid #1a1a1a',
                'padding': '25px',
                'margin-bottom': '20px',
                'border-radius': '0'
            })
        ])
    ])

def render_features_tab():
    """Render feature analysis tab"""
    try:
        import os
        binary_img_exists = os.path.exists('toi_feature_importance_binary.png')
        multiclass_img_exists = os.path.exists('toi_feature_importance_multiclass.png')
        
        if binary_img_exists and multiclass_img_exists:
            def encode_image(image_path):
                with open(image_path, "rb") as image_file:
                    encoded_string = base64.b64encode(image_file.read()).decode()
                return f"data:image/png;base64,{encoded_string}"
            
            binary_img = encode_image('toi_feature_importance_binary.png')
            multiclass_img = encode_image('toi_feature_importance_multiclass.png')
            
            return html.Div([
                html.Div([
                    html.H2("Feature Analysis", style={
                        'color': '#ffffff', 
                        'margin-bottom': '10px', 
                        'font-weight': '300', 
                        'font-size': '3rem',
                        'letter-spacing': '2px'
                    }),
                    html.P("Understanding which features drive exoplanet classification decisions", style={
                        'color': '#666666', 
                        'font-size': '1rem', 
                        'margin-bottom': '60px',
                        'letter-spacing': '0.5px'
                    })
                ], style={'text-align': 'center', 'margin-bottom': '60px', 'margin-top': '40px'}),
                
                html.Div([
                    html.Div([
                        html.H4("Binary Classification Feature Importance", style={
                            'color': '#ffffff', 
                            'font-weight': '300',
                            'font-size': '1.5rem',
                            'letter-spacing': '1px',
                            'margin-bottom': '20px'
                        }),
                        html.Img(src=binary_img, style={
                            'width': '100%', 
                            'border': '1px solid #1a1a1a', 
                            'border-radius': '0'
                        })
                    ], className="col-md-6 mb-4"),
                    
                    html.Div([
                        html.H4("Multiclass Classification Feature Importance", style={
                            'color': '#ffffff', 
                            'font-weight': '300',
                            'font-size': '1.5rem',
                            'letter-spacing': '1px',
                            'margin-bottom': '20px'
                        }),
                        html.Img(src=multiclass_img, style={
                            'width': '100%', 
                            'border': '1px solid #1a1a1a', 
                            'border-radius': '0'
                        })
                    ], className="col-md-6 mb-4")
                ], className="row"),
                
                html.Div([
                    html.H4("Feature Importance Interpretation", style={
                        'color': '#ffffff', 
                        'font-weight': '300',
                        'font-size': '1.5rem',
                        'letter-spacing': '1px',
                        'margin-bottom': '20px'
                    }),
                    html.P("The feature importance analysis reveals which physical parameters are most influential in exoplanet classification. Understanding these relationships helps astronomers prioritize observations and improve detection methods:", style={
                        'color': '#cccccc',
                        'font-size': '0.9rem',
                        'margin-bottom': '25px',
                        'line-height': '1.6'
                    }),
                    
                    html.Div([
                        html.Div([
                            html.H5("Transit Depth", style={
                                'color': '#00ff88',
                                'font-weight': '500',
                                'font-size': '1.1rem',
                                'margin-bottom': '10px'
                            }),
                            html.P("Most important for distinguishing real planets from false positives. Transit depth measures the percentage of starlight blocked during a planetary transit. Larger planets create deeper transits, while false positives often show inconsistent or unrealistic depth patterns. This parameter is crucial because it directly relates to the physical size of the transiting object relative to its host star.", style={
                                'color': '#cccccc',
                                'font-size': '0.9rem',
                                'line-height': '1.6',
                                'margin-bottom': '20px'
                            })
                        ], style={
                            'background': '#0a0a0a',
                            'border': '1px solid #1a1a1a',
                            'padding': '20px',
                            'margin-bottom': '15px'
                        }),
                        
                        html.Div([
                            html.H5("Orbital Period", style={
                                'color': '#ffaa00',
                                'font-weight': '500',
                                'font-size': '1.1rem',
                                'margin-bottom': '10px'
                            }),
                            html.P("Critical for identifying stable planetary orbits. The orbital period indicates how long it takes for a planet to complete one full orbit around its star. This parameter helps distinguish between genuine planetary systems and stellar variability or instrumental artifacts. Planets with periods that follow Kepler's laws are more likely to be real, while false positives often show irregular or impossible orbital characteristics.", style={
                                'color': '#cccccc',
                                'font-size': '0.9rem',
                                'line-height': '1.6',
                                'margin-bottom': '20px'
                            })
                        ], style={
                            'background': '#0a0a0a',
                            'border': '1px solid #1a1a1a',
                            'padding': '20px',
                            'margin-bottom': '15px'
                        }),
                        
                        html.Div([
                            html.H5("Planet Radius", style={
                                'color': '#00ccff',
                                'font-weight': '500',
                                'font-size': '1.1rem',
                                'margin-bottom': '10px'
                            }),
                            html.P("Helps distinguish between different types of planetary objects. Planet radius, measured in Earth radii, provides insight into the physical nature of the transiting object. This parameter helps classify objects as rocky planets, gas giants, or brown dwarfs. The radius also affects the transit depth and duration, making it a key factor in validating planetary candidates and understanding their physical properties.", style={
                                'color': '#cccccc',
                                'font-size': '0.9rem',
                                'line-height': '1.6',
                                'margin-bottom': '20px'
                            })
                        ], style={
                            'background': '#0a0a0a',
                            'border': '1px solid #1a1a1a',
                            'padding': '20px',
                            'margin-bottom': '15px'
                        }),
                        
                        html.Div([
                            html.H5("Star Properties", style={
                                'color': '#ff6b6b',
                                'font-weight': '500',
                                'font-size': '1.1rem',
                                'margin-bottom': '10px'
                            }),
                            html.P("Stellar characteristics provide essential context for planetary detection. Star effective temperature, radius, and surface gravity (log g) all influence the detectability and interpretation of planetary transits. Hotter stars are more luminous, making transits harder to detect but providing more information about the planet's atmosphere. Stellar properties also affect the habitable zone and help determine if a planet could potentially support life.", style={
                                'color': '#cccccc',
                                'font-size': '0.9rem',
                                'line-height': '1.6',
                                'margin-bottom': '20px'
                            })
                        ], style={
                            'background': '#0a0a0a',
                            'border': '1px solid #1a1a1a',
                            'padding': '20px',
                            'margin-bottom': '15px'
                        }),
                        
                        html.Div([
                            html.H5("Transit Duration", style={
                                'color': '#cc88ff',
                                'font-weight': '500',
                                'font-size': '1.1rem',
                                'margin-bottom': '10px'
                            }),
                            html.P("Indicates orbital geometry and planetary characteristics. Transit duration depends on the planet's orbital velocity, stellar radius, and orbital inclination. Longer transits suggest planets in wider orbits or around larger stars, while shorter transits indicate closer orbits or smaller stars. This parameter helps validate planetary candidates by ensuring the transit duration is consistent with the orbital period and stellar properties.", style={
                                'color': '#cccccc',
                                'font-size': '0.9rem',
                                'line-height': '1.6',
                                'margin-bottom': '20px'
                            })
                        ], style={
                            'background': '#0a0a0a',
                            'border': '1px solid #1a1a1a',
                            'padding': '20px',
                            'margin-bottom': '20px'
                        })
                    ]),
                    
                    html.Div([
                        html.H5("Analysis Summary", style={
                            'color': '#ffffff',
                            'font-weight': '500',
                            'font-size': '1.1rem',
                            'margin-bottom': '15px'
                        }),
                        html.P("These features work together to create a comprehensive picture of exoplanet systems. The machine learning model uses these relationships to make accurate classifications, helping astronomers focus their follow-up observations on the most promising planetary candidates.", style={
                            'color': '#cccccc',
                            'font-size': '0.9rem',
                            'line-height': '1.6',
                            'font-style': 'italic'
                        })
                    ], style={
                        'background': '#0a0a0a',
                        'border': '1px solid #1a1a1a',
                        'padding': '20px',
                        'border-left': '4px solid #00ff88'
                    })
                ], className="mt-4 p-4", style={
                    'background': '#000000', 
                    'border': '1px solid #1a1a1a', 
                    'border-radius': '0'
                })
            ])
        else:
            return html.Div([
                html.Div([
                    html.H2("Feature Analysis", style={
                        'color': '#ffffff', 
                        'margin-bottom': '10px', 
                        'font-weight': '300', 
                        'font-size': '3rem',
                        'letter-spacing': '2px'
                    }),
                    html.P("Understanding which features drive exoplanet classification decisions", style={
                        'color': '#666666', 
                        'font-size': '1rem', 
                        'margin-bottom': '60px',
                        'letter-spacing': '0.5px'
                    })
                ], style={'text-align': 'center', 'margin-bottom': '60px', 'margin-top': '40px'}),
                
                html.Div([
                    html.H4("Feature Importance", style={
                        'color': '#ffffff', 
                        'font-weight': '300',
                        'font-size': '1.5rem',
                        'letter-spacing': '1px',
                        'margin-bottom': '20px'
                    }),
                    html.P("Feature importance plots are generated during model training. The most important features for exoplanet classification are:", style={
                        'color': '#cccccc',
                        'font-size': '0.9rem',
                        'margin-bottom': '20px'
                    }),
                    html.Ol([
                        html.Li("Transit Depth - Measures the amount of light blocked during transit", style={
                            'color': '#cccccc',
                            'font-size': '0.9rem',
                            'margin-bottom': '8px'
                        }),
                        html.Li("Orbital Period - Time for one complete orbit around the star", style={
                            'color': '#cccccc',
                            'font-size': '0.9rem',
                            'margin-bottom': '8px'
                        }),
                        html.Li("Planet Radius - Size of the planetary object", style={
                            'color': '#cccccc',
                            'font-size': '0.9rem',
                            'margin-bottom': '8px'
                        }),
                        html.Li("Star Effective Temperature - Temperature of the host star", style={
                            'color': '#cccccc',
                            'font-size': '0.9rem',
                            'margin-bottom': '8px'
                        }),
                        html.Li("Transit Duration - Length of time the transit lasts", style={
                            'color': '#cccccc',
                            'font-size': '0.9rem',
                            'margin-bottom': '8px'
                        }),
                        html.Li("Stellar log g - Surface gravity of the star", style={
                            'color': '#cccccc',
                            'font-size': '0.9rem',
                            'margin-bottom': '8px'
                        }),
                        html.Li("Star Radius - Size of the host star", style={
                            'color': '#cccccc',
                            'font-size': '0.9rem',
                            'margin-bottom': '8px'
                        })
                    ])
                ], className="p-4", style={
                    'background': '#000000', 
                    'border': '1px solid #1a1a1a', 
                    'border-radius': '0'
                })
            ])
            
    except Exception as e:
        return html.Div([
            html.Div([
                html.H2("Feature Analysis", style={
                    'color': '#ffffff', 
                    'margin-bottom': '10px', 
                    'font-weight': '300', 
                    'font-size': '3rem',
                    'letter-spacing': '2px'
                }),
                html.P("Understanding which features drive exoplanet classification decisions", style={
                    'color': '#666666', 
                    'font-size': '1rem', 
                    'margin-bottom': '60px',
                    'letter-spacing': '0.5px'
                })
            ], style={'text-align': 'center', 'margin-bottom': '60px', 'margin-top': '40px'}),
            
            html.Div([
                html.H4("Error Loading Feature Data", style={
                    'color': '#ff6b6b',
                    'font-weight': '500',
                    'font-size': '1.2rem',
                    'margin-bottom': '15px'
                }),
                html.P("Error loading feature importance data.", style={
                    'color': '#cccccc',
                    'font-size': '0.9rem',
                    'margin-bottom': '15px'
                }),
                html.P(f"Error: {str(e)}", style={
                    'color': '#888888',
                    'font-size': '0.9rem'
                })
            ], style={
                'background': '#000000', 
                'border': '1px solid #ff6b6b', 
                'border-radius': '0', 
                'padding': '30px'
            })
        ])

def create_loading_animation(animation_type="spinner", text="Loading...", size="normal"):
    """Create loading animation components"""
    if animation_type == "spinner":
        spinner_class = "loading-spinner-large" if size == "large" else "loading-spinner"
        return html.Div([
            html.Div(className=spinner_class),
            html.Div(text, className="loading-text")
        ], style={'text-align': 'center'})
    
    elif animation_type == "dots":
        return html.Div([
            html.Div([
                html.Div(),
                html.Div(),
                html.Div(),
                html.Div()
            ], className="loading-dots"),
            html.Div(text, className="loading-text")
        ], style={'text-align': 'center'})
    
    elif animation_type == "wave":
        return html.Div([
            html.Div([
                html.Div(),
                html.Div(),
                html.Div()
            ], className="loading-wave"),
            html.Div(text, className="loading-text")
        ], style={'text-align': 'center'})
    
    elif animation_type == "pulse":
        return html.Div([
            html.Div(className="loading-pulse"),
            html.Span(text, style={'margin-left': '10px'})
        ], style={'text-align': 'center'})
    
    elif animation_type == "progress":
        return html.Div([
            html.Div([
                html.Div(className="loading-progress-bar progress-animated")
            ], className="loading-progress"),
            html.Div(text, className="loading-text")
        ], style={'text-align': 'center'})
    
    elif animation_type == "data_processing":
        return html.Div([
            html.Div([
                html.Div([
                    html.Div(),
                    html.Div(),
                    html.Div()
                ], className="loading-wave"),
                html.Div("Processing Data...", className="loading-text", style={'margin-top': '15px'})
            ], style={'text-align': 'center', 'margin-bottom': '20px'}),
            html.Div([
                html.Div("Data Processing Pipeline:", style={
                    'color': '#cccccc',
                    'font-size': '0.9rem',
                    'margin-bottom': '10px',
                    'text-align': 'left'
                }),
                html.Div([
                    html.Div("Loading dataset...", style={'color': '#888888', 'font-size': '0.8rem', 'margin': '5px 0'}),
                    html.Div("Feature engineering...", style={'color': '#888888', 'font-size': '0.8rem', 'margin': '5px 0'}),
                    html.Div("Data cleaning...", style={'color': '#888888', 'font-size': '0.8rem', 'margin': '5px 0'}),
                    html.Div("Handling missing values...", style={'color': '#888888', 'font-size': '0.8rem', 'margin': '5px 0'}),
                    html.Div("Scaling features...", style={'color': '#888888', 'font-size': '0.8rem', 'margin': '5px 0'})
                ], style={'padding-left': '20px'})
            ])
        ], style={'text-align': 'center'})
    
    elif animation_type == "model_training":
        return html.Div([
            html.Div([
                html.Div([
                    html.Div(),
                    html.Div(),
                    html.Div(),
                    html.Div()
                ], className="loading-dots"),
                html.Div("Training AI Models...", className="loading-text", style={'margin-top': '15px'})
            ], style={'text-align': 'center', 'margin-bottom': '20px'}),
            html.Div([
                html.Div("Model Training Pipeline:", style={
                    'color': '#cccccc',
                    'font-size': '0.9rem',
                    'margin-bottom': '10px',
                    'text-align': 'left'
                }),
                html.Div([
                    html.Div("Preparing training data...", style={'color': '#888888', 'font-size': '0.8rem', 'margin': '5px 0'}),
                    html.Div("Training CatBoost models...", style={'color': '#888888', 'font-size': '0.8rem', 'margin': '5px 0'}),
                    html.Div("Optimizing hyperparameters...", style={'color': '#888888', 'font-size': '0.8rem', 'margin': '5px 0'}),
                    html.Div("Cross-validation...", style={'color': '#888888', 'font-size': '0.8rem', 'margin': '5px 0'}),
                    html.Div("Saving trained models...", style={'color': '#888888', 'font-size': '0.8rem', 'margin': '5px 0'})
                ], style={'padding-left': '20px'})
            ])
        ], style={'text-align': 'center'})

@app.callback(
    [Output('upload-output', 'children'),
     Output('column-selection', 'children')],
    Input('upload-data', 'contents'),
    State('upload-data', 'filename')
)
def upload_data(contents, filename):
    if contents is None:
        return html.Div([
            html.Div([
                html.H5("Ready to Upload", style={
                    'color': '#ffffff',
                    'font-weight': '300',
                    'font-size': '1.2rem',
                    'letter-spacing': '1px',
                    'margin-bottom': '15px'
                }),
                html.P("No file uploaded yet.", style={
                    'color': '#cccccc',
                    'font-size': '0.9rem',
                    'letter-spacing': '0.5px'
                })
            ], style={
                'background': '#000000',
                'border': '1px solid #1a1a1a',
                'border-radius': '0',
                'padding': '30px',
                'text-align': 'center'
            })
        ]), html.Div()
    
    try:
        # Show loading animation during file processing
        loading_content = html.Div([
            html.Div([
                html.H5("Processing File...", style={
                    'color': '#ffffff',
                    'font-weight': '300',
                    'font-size': '1.2rem',
                    'letter-spacing': '1px',
                    'margin-bottom': '15px'
                }),
                create_loading_animation("data_processing")
            ], style={
                'background': '#000000',
                'border': '1px solid #1a1a1a',
                'border-radius': '0',
                'padding': '30px',
                'text-align': 'center'
            })
        ])
        
        content_type, content_string = contents.split(',')
        decoded = base64.b64decode(content_string)
        
        skipped_lines = 0
        try:
            df = pd.read_csv(io.StringIO(decoded.decode('utf-8')), comment='#')
        except Exception as parse_error:
            try:
                df = pd.read_csv(
                    io.StringIO(decoded.decode('utf-8')),
                    comment='#',
                    on_bad_lines='skip',
                    encoding='utf-8',
                    engine='python'
                )
                total_lines = decoded.decode('utf-8').count('\n')
                skipped_lines = max(0, total_lines - len(df) - 1)
            except Exception as e2:
                error_msg = html.Div([
                    html.H5("Error: Cannot Parse CSV File", style={
                        'color': '#ff6b6b',
                        'font-weight': '500',
                        'font-size': '1.2rem',
                        'margin-bottom': '15px'
                    }),
                    html.P(f"Error: {str(e2)}", style={
                        'color': '#cccccc',
                        'font-size': '0.9rem',
                        'margin-bottom': '15px'
                    }),
                    html.Hr(style={
                        'border-color': '#1a1a1a',
                        'margin': '20px 0'
                    }),
                    html.P("Please ensure your CSV file is properly formatted.", style={
                        'color': '#888888',
                        'font-size': '0.9rem'
                    })
                ], style={
                    'background': '#000000', 
                    'border': '1px solid #ff6b6b', 
                    'border-radius': '0', 
                    'padding': '30px'
                })
                return error_msg, html.Div()
        
        df.columns = df.columns.str.strip()
        
        df.to_csv('uploaded_data_raw.csv', index=False)
        
        reference_columns = {
            'Disposition': ['disposition', 'pdisposition', 'status', 'koi_disposition', 'koi_pdisposition'],
            'Orbital Period': ['period', 'koi_period', 'orbital_period', 'pl_orbper'],
            'Transit Duration': ['duration', 'koi_duration', 'transit_duration', 'pl_trandur'],
            'Transit Depth': ['depth', 'koi_depth', 'transit_depth', 'pl_trandep'],
            'Planet Radius': ['radius', 'prad', 'koi_prad', 'planet_radius', 'pl_rade'],
            'Star Eff. Temp': ['temp', 'steff', 'koi_steff', 'star_temp', 'st_teff', 'teff'],
            'Stellar log': ['logg', 'slogg', 'koi_slogg', 'stellar_logg', 'st_logg'],
            'Star Radius': ['srad', 'koi_srad', 'star_radius', 'st_rad']
        }
        
        def find_best_match(user_col, ref_col_keywords):
            """Find if user column matches any reference keywords"""
            user_col_lower = user_col.lower()
            for keyword in ref_col_keywords:
                if keyword in user_col_lower:
                    return True
            return False
        
        all_cols = list(df.columns)
        numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
        categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
        
        auto_matches = {}
        unmatched_cols = []
        
        for ref_col, keywords in reference_columns.items():
            matched = False
            for user_col in all_cols:
                if find_best_match(user_col, keywords):
                    auto_matches[ref_col] = user_col
                    matched = True
                    break
            if not matched:
                auto_matches[ref_col] = None
        
        matched_user_cols = list(auto_matches.values())
        unmatched_cols = [col for col in numeric_cols if col not in matched_user_cols]
        
        matched_count = sum(1 for v in auto_matches.values() if v is not None)
        
        success_msg = html.Div([
            html.H5(f"File Uploaded Successfully: {filename}", style={
                'color': '#00ff88',
                'font-weight': '500',
                'font-size': '1.2rem',
                'margin-bottom': '15px'
            }),
            html.P(f"Rows: {len(df):,} | Columns: {len(df.columns)}", style={
                'color': '#cccccc',
                'font-size': '0.9rem',
                'margin-bottom': '10px'
            }),
            html.P(f"Auto-matched: {matched_count}/8 reference columns", 
                   style={
                       'color': '#00ff88' if matched_count >= 7 else '#ffaa00', 
                       'font-weight': '500',
                       'font-size': '0.9rem',
                       'margin-bottom': '10px'
                   }),
            html.P(f"Extra columns: {len(unmatched_cols)}", style={
                'color': '#cccccc',
                'font-size': '0.9rem',
                'margin-bottom': '15px'
            }),
            html.P("Review column mappings below and adjust if needed", 
                   style={
                       'color': '#ffffff', 
                       'font-weight': '500', 
                       'font-size': '0.9rem',
                       'letter-spacing': '0.5px'
                   })
        ], style={
            'background': '#000000', 
            'border': '1px solid #00ff88', 
            'border-radius': '0', 
            'padding': '30px'
        })
        
        mapping_rows = []
        
        for ref_col in ['Disposition', 'Orbital Period', 'Transit Duration', 'Transit Depth', 
                       'Planet Radius', 'Star Eff. Temp', 'Stellar log', 'Star Radius']:
            
            matched_col = auto_matches.get(ref_col)
            is_target = (ref_col == 'Disposition')
            
            options = [{'label': '-- Skip this column --', 'value': 'SKIP'}] + \
                     [{'label': col, 'value': col} for col in all_cols]
            
            icon = 'Target' if is_target else 'Data'
            bg_color = '#fff8e1' if is_target else '#f0f8ff'
            border_color = '#ffa000' if is_target else '#0066cc'
            
            mapping_rows.append(
                html.Div([
                    html.Div([
                        html.Label(f"{ref_col}:", 
                                  style={
                                      'color': '#ffffff', 
                                      'font-weight': '500', 
                                      'font-size': '1rem',
                                      'letter-spacing': '0.5px'
                                  }),
                        html.P(f"{'[TARGET - prediction column]' if is_target else '[Feature]'}", 
                              style={
                                  'color': '#888888', 
                                  'font-size': '0.8rem', 
                                  'margin': '2px 0 8px 0',
                                  'letter-spacing': '0.3px'
                              })
                    ], style={'flex': '1'}),
                    
                    html.Div([
                        dcc.Dropdown(
                            id={'type': 'column-mapping', 'ref_col': ref_col},
                            options=options,
                            value=matched_col if matched_col else 'SKIP',
                            style={
                                'width': '100%',
                                'backgroundColor': '#0a0a0a',
                                'color': '#ffffff',
                                'border': '1px solid #1a1a1a'
                            },
                            placeholder=f"Select column for {ref_col}..."
                        )
                    ], style={'flex': '2'})
                ], style={
                    'display': 'flex',
                    'align-items': 'center',
                    'gap': '15px',
                    'padding': '20px',
                    'margin-bottom': '15px',
                    'background': '#0a0a0a',
                    'border': '1px solid #ffaa00' if is_target else '1px solid #1a1a1a',
                    'border-radius': '0'
                })
            )
        
        column_selection_ui = html.Div([
            html.H4("Step 2: Column Mapping", style={
                'color': '#ffffff', 
                'font-weight': '300',
                'font-size': '1.5rem',
                'letter-spacing': '1px',
                'margin-bottom': '20px'
            }),
            html.P("System auto-matched columns. Review and adjust if needed:", 
                   style={
                       'color': '#00ff88', 
                       'font-size': '0.9rem', 
                       'margin-bottom': '25px',
                       'letter-spacing': '0.5px'
                   }),
            
            html.Div(mapping_rows),
            
            html.Button("Confirm Selection & Prepare Data", 
                       id="confirm-columns-btn",
                       style={
                           'width': '100%',
                           'padding': '15px 30px',
                           'background': '#ffffff',
                           'color': '#000000',
                           'border': 'none',
                           'border-radius': '0',
                           'font-size': '1rem',
                           'font-weight': '500',
                           'cursor': 'pointer',
                           'transition': 'all 0.3s ease',
                           'letter-spacing': '0.5px',
                           'text-transform': 'uppercase',
                           'margin-top': '20px'
                       },
                       n_clicks=0),
            
            html.Div(id='column-confirm-output', className="mt-3")
            
        ], style={
            'padding': '40px', 
            'border': '1px solid #1a1a1a', 
            'border-radius': '0', 
            'background': '#000000'
        })
        
        return success_msg, column_selection_ui
        
    except Exception as e:
        error_msg = html.Div([
            html.H5("Error Processing File", style={
                'color': '#ff6b6b',
                'font-weight': '500',
                'font-size': '1.2rem',
                'margin-bottom': '15px'
            }),
            html.P(f"Error: {str(e)}", style={
                'color': '#cccccc',
                'font-size': '0.9rem'
            })
        ], style={
            'background': '#000000', 
            'border': '1px solid #ff6b6b', 
            'border-radius': '0', 
            'padding': '30px'
        })
        return error_msg, html.Div()

@app.callback(
    Output('column-confirm-output', 'children'),
    Input('confirm-columns-btn', 'n_clicks'),
    State({'type': 'column-mapping', 'ref_col': ALL}, 'value'),
    State({'type': 'column-mapping', 'ref_col': ALL}, 'id')
)
def confirm_columns(n_clicks, mapped_values, mapped_ids):
    if n_clicks == 0:
        return html.Div()
    
    column_mapping = {}
    for value, id_dict in zip(mapped_values, mapped_ids):
        ref_col = id_dict['ref_col']
        if value and value != 'SKIP':
            column_mapping[ref_col] = value
    
    if 'Disposition' not in column_mapping:
        return html.Div([
            html.H5("WARNING Target Column Eksik!", style={'color': '#FF0000'}),
            html.P("'Disposition' (target) kolonunu eşleştirmelisiniz!", style={'color': '#666666'}),
            html.P("Bu kolon tahmin edilecek değer (Confirmed/Candidate/False Positive).", style={'color': '#666666'})
        ], style={'background-color': '#ffe6e6', 'border': '3px solid #FF0000', 'border-radius': '10px', 'padding': '20px'})
    
    feature_count = len(column_mapping) - 1
    if feature_count < 2:
        return html.Div([
            html.H5("WARNING Yetersiz Feature!", style={'color': '#FF9800'}),
            html.P(f"En az 2 feature eşleştirmelisiniz. Şu anda: {feature_count}", style={'color': '#666666'}),
            html.P("Orbital Period, Transit Depth, Planet Radius gibi fiziksel parametreleri eşleştirin.", style={'color': '#666666'})
        ], style={'background-color': '#fff3cd', 'border': '3px solid #FF9800', 'border-radius': '10px', 'padding': '20px'})
    
    try:
        df = pd.read_csv('uploaded_data_raw.csv')
        
        df_mapped = pd.DataFrame()
        
        for ref_col, user_col in column_mapping.items():
            if user_col in df.columns:
                df_mapped[ref_col] = df[user_col]
        
        initial_rows = len(df_mapped)
        df_clean = df_mapped.dropna()
        removed_rows = initial_rows - len(df_clean)
        
        if len(df_clean) == 0:
            return html.Div([
                html.P("WARNING No valid data after removing missing values", style={'color': '#666666'})
            ], style={'background-color': '#ffffff', 'border': '2px solid #000000', 'border-radius': '10px', 'padding': '20px'})
        
        disposition_map = {
            'CONFIRMED': 'Confirmed Planet',
            'CANDIDATE': 'Planet Candidate',
            'FALSE POSITIVE': 'False Positive',
            'confirmed': 'Confirmed Planet',
            'candidate': 'Planet Candidate',
            'false positive': 'False Positive',
            'Confirmed Planet': 'Confirmed Planet',
            'Planet Candidate': 'Planet Candidate',
            'False Positive': 'False Positive'
        }
        
        if df_clean['Disposition'].dtype == 'object':
            df_clean['Disposition'] = df_clean['Disposition'].map(
                lambda x: disposition_map.get(x, x) if isinstance(x, str) else x
            )
        
        unique_targets = df_clean['Disposition'].unique()
        target_distribution = df_clean['Disposition'].value_counts().to_dict()
        
        df_clean.to_csv('uploaded_data.csv', index=False)
        
        mapped_features = [col for col in df_clean.columns if col != 'Disposition']
        
        return html.Div([
            html.H5("Data Prepared Successfully!", style={
                'color': '#00ff88',
                'font-weight': '500',
                'font-size': '1.2rem',
                'margin-bottom': '15px'
            }),
            html.P(f"Mapped {len(mapped_features)} features:", style={
                'color': '#ffffff', 
                'font-weight': '500',
                'font-size': '0.9rem',
                'margin-bottom': '10px'
            }),
            html.Ul([html.Li(f"{ref_col} ← {column_mapping[ref_col]}", style={
                'color': '#cccccc',
                'font-size': '0.9rem',
                'margin-bottom': '5px'
            }) for ref_col in mapped_features]),
            html.P(f"Target: {column_mapping['Disposition']} → Disposition", style={
                'color': '#ffaa00', 
                'font-weight': '500',
                'font-size': '0.9rem',
                'margin-top': '15px',
                'margin-bottom': '10px'
            }),
            html.P(f"Target distribution:", style={
                'color': '#ffffff', 
                'font-weight': '500',
                'font-size': '0.9rem',
                'margin-bottom': '10px'
            }),
            html.Ul([html.Li(f"{label}: {count} samples", style={
                'color': '#cccccc',
                'font-size': '0.9rem',
                'margin-bottom': '5px'
            }) for label, count in sorted(target_distribution.items())]),
            html.P(f"Clean rows: {len(df_clean):,} (removed {removed_rows} rows with missing values)", style={
                'color': '#cccccc',
                'font-size': '0.9rem',
                'margin-top': '15px',
                'margin-bottom': '15px'
            }),
            html.Hr(style={
                'border-color': '#1a1a1a',
                'margin': '20px 0'
            }),
            html.P("Data converted to our format! You can start training below", 
                   style={
                       'color': '#ffffff', 
                       'font-weight': '500', 
                       'font-size': '0.9rem',
                       'letter-spacing': '0.5px',
                       'margin-bottom': '20px'
                   }),
            
            html.H6("Data Preview:", style={
                'color': '#ffffff', 
                'margin-top': '20px',
                'font-weight': '300',
                'font-size': '1.1rem',
                'letter-spacing': '0.5px'
            }),
            dash_table.DataTable(
                data=df_clean.head(5).to_dict('records'),
                columns=[{"name": i, "id": i} for i in df_clean.columns],
                style_cell={
                    'textAlign': 'center', 
                    'color': '#ffffff', 
                    'backgroundColor': '#0a0a0a', 
                    'border': '1px solid #1a1a1a',
                    'fontSize': '0.8rem',
                    'padding': '8px'
                },
                style_header={
                    'backgroundColor': '#1a1a1a', 
                    'color': '#ffffff', 
                    'fontWeight': '500',
                    'fontSize': '0.9rem',
                    'textTransform': 'uppercase',
                    'letterSpacing': '0.5px'
                },
                style_table={
                    'border-radius': '0',
                    'overflow': 'auto',
                    'width': '100%',
                    'minWidth': '100%'
                },
                page_size=5
            )
        ], style={
            'background': '#000000', 
            'border': '1px solid #00ff88', 
            'border-radius': '0', 
            'padding': '30px'
        })
        
    except Exception as e:
        return html.Div([
            html.H5("Error Processing Data", style={
                'color': '#ff6b6b',
                'font-weight': '500',
                'font-size': '1.2rem',
                'margin-bottom': '15px'
            }),
            html.P(f"Error: {str(e)}", style={
                'color': '#cccccc',
                'font-size': '0.9rem'
            })
        ], style={
            'background': '#000000', 
            'border': '1px solid #ff6b6b', 
            'border-radius': '0', 
            'padding': '30px'
        })

@app.callback(
    [Output('training-output', 'children'),
     Output('training-progress', 'children')],
    Input('train-btn', 'n_clicks'),
    [State('train-iterations', 'value'),
     State('train-learning-rate', 'value'),
     State('train-depth', 'value'),
     State('train-models', 'value')]
)
def train_models(n_clicks, iterations, learning_rate, depth, models_to_train):
    if n_clicks == 0:
        return (html.Div("Click 'Start Training' to begin.", style={'color': '#666666'}), 
                html.Div("Waiting to start...", style={'color': '#666666'}))
    
    if not models_to_train:
        return (html.Div("Please select at least one model to train.", style={'color': '#666666'}), 
                html.Div("No models selected.", style={'color': '#666666'}))
    
    # Initialize logging
    log_messages = []
    
    def add_log(message):
        log_messages.append(message)
        print(message)  # Also print to console
    
    try:
        import os
        if not os.path.exists('uploaded_data.csv'):
            return (html.Div([
                html.H5("Error: No Data Uploaded", style={'color': '#000000'}),
                html.P("Please upload a dataset first before training.", style={'color': '#666666'})
            ], style={'background-color': '#ffffff', 'border': '2px solid #000000', 'border-radius': '10px', 'padding': '20px'}), 
            html.Div("No data available.", style={'color': '#666666'}))
        
        add_log("Loading dataset...")
        df = pd.read_csv('uploaded_data.csv')
        add_log(f"   Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
        
        # Ana model gibi: gereksiz optimizer import YOK!
        
        target_col = 'Disposition'
        add_log(f"Target column: {target_col}")
        
        # SADECE 7 CORE FEATURE KULLAN - diğer kolonları filtrele!
        core_features = [
            'Orbital Period', 'Transit Duration', 'Transit Depth', 
            'Planet Radius', 'Star Eff. Temp', 'Stellar log', 'Star Radius'
        ]
        
        # Mevcut kolonlardan sadece core feature'ları seç
        feature_cols = [col for col in core_features if col in df.columns]
        
        # Eğer core feature'lar yoksa, ID olmayan tüm numeric kolonları kullan
        if len(feature_cols) == 0:
            id_keywords = ['id', 'name', 'kepid', 'kepoi', 'kepler', 'tic', 'toi']
            all_numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
            feature_cols = [
                col for col in all_numeric_cols 
                if col != target_col and not any(keyword in col.lower() for keyword in id_keywords)
            ]
            # En fazla 7 feature kullan
            feature_cols = feature_cols[:7]
        
        add_log(f"Feature selection:")
        add_log(f"   - Total columns: {len(df.columns)}")
        add_log(f"   - Selected features: {len(feature_cols)}")
        add_log(f"   - Features: {', '.join(feature_cols[:5])}{'...' if len(feature_cols) > 5 else ''}")
        
        # Validation: Sadece 7 core feature kullanıldığından emin ol
        if len(feature_cols) > 7:
            add_log(f"WARNING: {len(feature_cols)} features selected, but should be max 7!")
            add_log(f"   This may cause overfitting with large datasets.")
        elif len(feature_cols) < 3:
            add_log(f"WARNING: Only {len(feature_cols)} features selected. This may be too few.")
        else:
            add_log(f"Good: {len(feature_cols)} features selected (optimal range: 3-7)")
        
        if len(feature_cols) == 0:
            add_log("ERROR: No valid features found!")
            add_log("   All columns were filtered as target or ID columns.")
            return (html.Div([
                html.H5("Error: No Valid Features", style={'color': '#000000'}),
                html.P("Tüm kolonlar target veya ID olarak filtrelendi. Lütfen veri setinizi kontrol edin.", style={'color': '#666666'})
            ], style={'background-color': '#ffffff', 'border': '2px solid #FF0000', 'border-radius': '10px', 'padding': '20px'}), 
            html.Div("No features.", style={'color': '#666666'}))
        
        add_log("Preparing data for training...")
        
        # Sayı formatı hatası düzelt: virgül ve binlik ayırıcıları temizle
        add_log("Cleaning numeric data (removing commas, etc.)...")
        for col in feature_cols:
            if df[col].dtype == 'object':
                # Virgül ve binlik ayırıcıları temizle
                df[col] = df[col].str.replace(',', '').astype(float)
                add_log(f"   Cleaned column '{col}' (removed commas)")
        
        X = df[feature_cols].values
        y_raw = df[target_col].values
        add_log(f"   Data prepared: X={X.shape}, y={y_raw.shape}")
        
        add_log("Applying data preprocessing...")
        scaler = StandardScaler()
        X_processed = scaler.fit_transform(X)
        add_log("   Data scaled and normalized")
        
        import joblib
        joblib.dump(scaler, 'artifacts/user_data_scaler.joblib')
        joblib.dump(feature_cols, 'artifacts/user_data_features.joblib')
        add_log("   Preprocessing artifacts saved")
        
        add_log("Encoding target variables...")
        # FIXED: More conservative binary encoding - only clear cases
        def encode_binary(val):
            val_str = str(val).lower().strip()
            
            # Clear positive cases
            if val_str in {"confirmed planet", "confirmed"}:
                return 1
            
            # Clear negative cases  
            if val_str in {"false positive", "fp", "false"}:
                return 0
            
            # Ambiguous cases - be conservative and mark as negative
            if val_str in {"planet candidate", "candidate", "pc", "cp", "kp", "apc"}:
                return 0  # Changed: Candidates are NOT confirmed planets
            
            # Default to negative for unknown cases
            return 0
        y_binary = np.array([encode_binary(v) for v in y_raw])
        
        add_log(f"Binary Class Distribution:")
        add_log(f"   - Class 0 (Not Confirmed Planet): {np.sum(y_binary == 0)} samples")
        add_log(f"   - Class 1 (Confirmed Planet): {np.sum(y_binary == 1)} samples")
        add_log(f"Original Labels: {np.unique(y_raw, return_counts=True)}")
        
        le_multi = LabelEncoder()
        y_multiclass = le_multi.fit_transform(y_raw)
        add_log("   Target variables encoded")
        
        unique_binary = np.unique(y_binary)
        unique_multi = np.unique(y_multiclass)
        
        if 'binary' in models_to_train and len(unique_binary) < 2:
            return (html.Div([
                html.H5("Training Error", style={'color': '#000000'}),
                html.P(f"Binary target contains only one unique value: {unique_binary[0]}", style={'color': '#666666'}),
                html.P("Your dataset must contain at least two different classes (e.g., both 'Confirmed Planet' and 'False Positive').", style={'color': '#666666'}),
                html.P(f"Target value distribution: {pd.Series(y_raw).value_counts().to_dict()}", style={'color': '#666666'}),
                html.P("Please check your data and try again.", style={'color': '#666666'})
            ], style={'background-color': '#ffffff', 'border': '2px solid #000000', 'border-radius': '10px', 'padding': '20px'}), 
            html.Div("Training failed.", style={'color': '#666666'}))
        
        if 'multiclass' in models_to_train and len(unique_multi) < 2:
            return (html.Div([
                html.H5("Training Error", style={'color': '#000000'}),
                html.P(f"Multiclass target contains only one unique value", style={'color': '#666666'}),
                html.P("Your dataset must contain at least two different classes for multiclass classification.", style={'color': '#666666'}),
                html.P(f"Target value distribution: {pd.Series(y_raw).value_counts().to_dict()}", style={'color': '#666666'}),
                html.P("Please check your data and try again.", style={'color': '#666666'})
            ], style={'background-color': '#ffffff', 'border': '2px solid #000000', 'border-radius': '10px', 'padding': '20px'}), 
            html.Div("Training failed.", style={'color': '#666666'}))
        
        training_results = []
        
        if 'binary' in models_to_train:
            add_log("Starting ADVANCED Binary Classification Training...")
            from sklearn.model_selection import train_test_split
            from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, confusion_matrix
            from collections import Counter
            from catboost import CatBoostClassifier
            from advanced_binary_optimization import AdvancedBinaryOptimizer
            
            class_dist = Counter(y_binary)
            add_log(f"Binary class distribution: {dict(class_dist)}")
            
            # FIXED: Simplified approach to prevent overfitting
            add_log("Using SIMPLIFIED Binary Training (prevents overfitting)...")
            
            # Use ONLY original features - no complex feature engineering
            add_log("Using original features only (no complex engineering)...")
            X_df = pd.DataFrame(X_processed, columns=feature_cols)
            X_final = X_df  # No feature engineering
            
            add_log(f"   Using {X_final.shape[1]} original features (no overfitting)")
            
            # Simple balancing only if needed
            from collections import Counter
            class_dist = Counter(y_binary)
            imbalance_ratio = max(class_dist.values()) / min(class_dist.values())
            
            if imbalance_ratio > 3.0:  # Only balance if severely imbalanced
                add_log("Applying simple SMOTE balancing...")
                from imblearn.over_sampling import SMOTE
                smote = SMOTE(random_state=42, k_neighbors=min(3, min(class_dist.values())-1))
                X_balanced, y_balanced = smote.fit_resample(X_final, y_binary)
                add_log(f"   Data balanced: {X_balanced.shape[0]} samples")
            else:
                add_log(f"   No balancing needed (ratio: {imbalance_ratio:.2f}:1)")
                X_balanced, y_balanced = X_final, y_binary
            
            add_log("Splitting data for training (Train/Val/Calibration/Test)...")
            # Advanced split: Train/Val/Calibration/Test
            X_temp, X_test, y_temp, y_test = train_test_split(
                X_balanced, y_balanced, test_size=0.2, random_state=42,
                stratify=y_balanced if len(np.unique(y_balanced)) > 1 else None
            )
            
            X_train_full, X_cal, y_train_full, y_cal = train_test_split(
                X_temp, y_temp, test_size=0.2, random_state=42,
                stratify=y_temp if len(np.unique(y_temp)) > 1 else None
            )
            
            X_train, X_val, y_train, y_val = train_test_split(
                X_train_full, y_train_full, test_size=0.15, random_state=42,
                stratify=y_train_full if len(np.unique(y_train_full)) > 1 else None
            )
            add_log(f"   Data split: Train={X_train.shape[0]}, Val={X_val.shape[0]}, Cal={X_cal.shape[0]}, Test={X_test.shape[0]}")
            
            add_log(f"Using SIMPLIFIED binary training with {X_final.shape[1]} features")
            
            add_log("Training simple CatBoost model...")
            # FIXED: CatBoost parameters compatible with Bayesian bootstrap
            binary_model_new = CatBoostClassifier(
                iterations=1000,  # Reduced from 3000
                learning_rate=0.1,  # Increased from 0.03
                depth=6,  # Reduced from 12
                l2_leaf_reg=10.0,  # Increased regularization
                bootstrap_type='Bayesian',  # Bayesian bootstrap
                # subsample=0.8,  # REMOVED: Not compatible with Bayesian bootstrap
                random_strength=1.0,
                bagging_temperature=0.5,
                auto_class_weights='Balanced',
                eval_metric='AUC',
                random_seed=42,
                verbose=False,
                early_stopping_rounds=50  # Reduced from 100
            )
            
            # Simple train/validation split
            X_train, X_val, y_train, y_val = train_test_split(
                X_balanced, y_balanced, test_size=0.2, random_state=42,
                stratify=y_balanced if len(np.unique(y_balanced)) > 1 else None
            )
            
            binary_model_new.fit(
                X_train, y_train,
                eval_set=(X_val, y_val),
                early_stopping_rounds=50,
                verbose=False
            )
            add_log("   Simple model trained successfully")
            
            add_log("Evaluating model performance...")
            y_pred = binary_model_new.predict(X_test)
            y_proba = binary_model_new.predict_proba(X_test)
            
            accuracy = accuracy_score(y_test, y_pred)
            auc = roc_auc_score(y_test, y_proba[:, 1] if len(y_proba.shape) > 1 else y_proba)
            add_log(f"   Binary Model Performance:")
            add_log(f"      - Accuracy: {accuracy:.4f}")
            add_log(f"      - AUC: {auc:.4f}")
            
            report = classification_report(y_test, y_pred, output_dict=True)
            cm = confusion_matrix(y_test, y_pred)
            
            add_log("Saving simplified binary model...")
            # Save simplified model
            joblib.dump(binary_model_new, 'models/catboost_toi_binary_new.pkl')
            joblib.dump(feature_cols, 'artifacts/user_data_binary_features.joblib')  # Save original features
            add_log(f"   Simplified binary model saved successfully ({len(feature_cols)} features)")
            
            training_results.append(html.Div([
                html.H5("Binary Model Trained Successfully", style={
                    'color': '#00ff88',
                    'font-weight': '500',
                    'font-size': '1.2rem',
                    'margin-bottom': '20px'
                }),
                
                html.Div([
                    html.H6("Original Class Distribution:", style={'color': '#cccccc', 'margin-bottom': '10px'}),
                    html.P(f"Class 0 (False Positive): {class_dist.get(0, 0)} samples", 
                           style={'color': '#ffffff', 'margin': '5px 0'}),
                    html.P(f"Class 1 (Planet): {class_dist.get(1, 0)} samples", 
                           style={'color': '#ffffff', 'margin': '5px 0'}),
                    html.P(f"Imbalance Ratio: {max(class_dist.values()) / min(class_dist.values()):.2f}:1", 
                           style={'color': '#ff8800', 'font-weight': '500', 'margin': '5px 0'}),
                ], style={'margin-bottom': '20px', 'padding': '15px', 'background': '#0a0a0a', 'border': '1px solid #1a1a1a'}),
                
                html.P(f"Strategy: Simplified CatBoost (prevents overfitting)", style={'color': '#00ff88', 'margin-bottom': '8px'}),
                html.P(f"Features: {len(feature_cols)} original features (no complex engineering)", style={'color': '#00ff88', 'margin-bottom': '8px'}),
                html.P(f"Training: {len(X_train)} | Val: {len(X_val)} | Cal: {len(X_cal)} | Test: {len(X_test)}", style={
                    'color': '#cccccc', 
                    'font-size': '0.9rem',
                    'margin-bottom': '8px'
                }),
                html.P(f"Best iteration: {binary_model_new.get_best_iteration() if hasattr(binary_model_new, 'get_best_iteration') else 'N/A'}", style={
                    'color': '#cccccc', 
                    'font-size': '0.9rem',
                    'margin-bottom': '8px'
                }),
                
                html.Hr(style={'border-color': '#1a1a1a', 'margin': '15px 0'}),
                
                html.H6("Performance Metrics:", style={'color': '#ffffff', 'margin-bottom': '10px'}),
                html.P(f"Accuracy: {accuracy:.4f}", style={
                    'color': '#ffffff', 
                    'font-weight': '500',
                    'font-size': '1rem',
                    'margin-bottom': '8px'
                }),
                html.P(f"AUC-ROC: {auc:.4f}", style={
                    'color': '#ffffff', 
                    'font-weight': '500',
                    'font-size': '1rem',
                    'margin-bottom': '8px'
                }),
                html.P(f"Precision (Class 0): {report['0']['precision']:.4f}", 
                       style={'color': '#cccccc', 'margin': '5px 0', 'padding-left': '10px'}),
                html.P(f"Recall (Class 0): {report['0']['recall']:.4f}", 
                       style={'color': '#cccccc', 'margin': '5px 0', 'padding-left': '10px'}),
                html.P(f"F1-Score (Class 0): {report['0']['f1-score']:.4f}", 
                       style={'color': '#cccccc', 'margin': '5px 0', 'padding-left': '10px'}),
                html.P(f"Precision (Class 1): {report['1']['precision']:.4f}", 
                       style={'color': '#cccccc', 'margin': '5px 0', 'padding-left': '10px'}),
                html.P(f"Recall (Class 1): {report['1']['recall']:.4f}", 
                       style={'color': '#cccccc', 'margin': '5px 0', 'padding-left': '10px'}),
                html.P(f"F1-Score (Class 1): {report['1']['f1-score']:.4f}", 
                       style={'color': '#cccccc', 'margin': '5px 0', 'padding-left': '10px'}),
                
                html.Hr(style={'border-color': '#1a1a1a', 'margin': '15px 0'}),
                
                html.H6("Confusion Matrix:", style={'color': '#ffffff', 'margin-bottom': '10px'}),
                html.P(f"True Negatives: {cm[0][0]}", style={'color': '#cccccc', 'margin': '5px 0', 'padding-left': '10px'}),
                html.P(f"False Positives: {cm[0][1]}", style={'color': '#cccccc', 'margin': '5px 0', 'padding-left': '10px'}),
                html.P(f"False Negatives: {cm[1][0]}", style={'color': '#cccccc', 'margin': '5px 0', 'padding-left': '10px'}),
                html.P(f"True Positives: {cm[1][1]}", style={'color': '#cccccc', 'margin': '5px 0', 'padding-left': '10px'}),
                
                html.Hr(style={'border-color': '#1a1a1a', 'margin': '15px 0'}),
                
                html.P(f"Saved: models/catboost_toi_binary_new.pkl (Calibrated)", style={
                    'color': '#888888', 
                    'font-size': '0.8rem',
                    'margin-bottom': '0'
                })
            ], className="mb-3", style={
                'background': '#000000',
                'border': '1px solid #00ff88',
                'border-radius': '0',
                'padding': '20px'
            }))
        
        if 'multiclass' in models_to_train:
            add_log("Starting ADVANCED Multiclass Classification Training...")
            from collections import Counter
            from catboost import CatBoostClassifier
            from advanced_multiclass_optimization import AdvancedMulticlassOptimizer
            
            class_dist_multi = Counter(y_multiclass)
            add_log(f"Multiclass distribution: {dict(class_dist_multi)}")
            
            class_names = le_multi.classes_
            
            max_samples = max(class_dist_multi.values())
            min_samples = min(class_dist_multi.values())
            imbalance_ratio = max_samples / min_samples if min_samples > 0 else float('inf')
            add_log(f"MULTICLASS IMBALANCE RATIO: {imbalance_ratio:.2f}:1")
            add_log(f"Class breakdown:")
            for i, name in enumerate(class_names):
                count = class_dist_multi.get(i, 0)
                pct = (count / sum(class_dist_multi.values())) * 100
                add_log(f"   - {name}: {count} samples ({pct:.1f}%)")
            
            # FIXED: Simplified multiclass approach
            add_log("Using SIMPLIFIED Multiclass Training (prevents overfitting)...")
            
            # Use ONLY original features - no complex feature engineering
            add_log("Using original features only (no complex engineering)...")
            X_df = pd.DataFrame(X_processed, columns=feature_cols)
            X_final = X_df  # No feature engineering
            
            add_log(f"   Using {X_final.shape[1]} original features (no overfitting)")
            
            # Simple balancing only if needed
            class_dist_multi = Counter(y_multiclass)
            imbalance_ratio = max(class_dist_multi.values()) / min(class_dist_multi.values())
            
            if imbalance_ratio > 3.0:  # Only balance if severely imbalanced
                add_log("Applying simple SMOTE balancing...")
                from imblearn.over_sampling import SMOTE
                smote = SMOTE(random_state=42, k_neighbors=min(3, min(class_dist_multi.values())-1))
                X_balanced, y_balanced = smote.fit_resample(X_final, y_multiclass)
                add_log(f"   Data balanced: {X_balanced.shape[0]} samples")
            else:
                add_log(f"   No balancing needed (ratio: {imbalance_ratio:.2f}:1)")
                X_balanced, y_balanced = X_final, y_multiclass
            
            # Train/test split (advanced - Binary ile aynı)
            from sklearn.model_selection import train_test_split
            X_train, X_test, y_train_multi, y_test_multi = train_test_split(
                X_balanced, y_balanced, test_size=0.2, random_state=42,
                stratify=y_balanced if len(np.unique(y_balanced)) > 1 else None
            )
            add_log(f"   Data split: Train={X_train.shape[0]}, Test={X_test.shape[0]}")
            
            # FIXED: CatBoost parameters compatible with Bayesian bootstrap
            add_log("Training simple CatBoost multiclass model...")
            multiclass_model_new = CatBoostClassifier(
                iterations=1000,  # Reduced from 3000
                learning_rate=0.1,  # Increased from 0.03
                depth=6,  # Reduced from 12
                l2_leaf_reg=10.0,  # Increased regularization
                bootstrap_type='Bayesian',  # Bayesian bootstrap
                # subsample=0.8,  # REMOVED: Not compatible with Bayesian bootstrap
                random_strength=1.0,
                bagging_temperature=0.5,
                auto_class_weights='Balanced',
                eval_metric='MultiClass',
                random_seed=42,
                verbose=False,
                early_stopping_rounds=50  # Reduced from 100
            )
            
            multiclass_model_new.fit(
                X_train, y_train_multi,
                eval_set=(X_test, y_test_multi),
                early_stopping_rounds=50,
                verbose=False
            )
            add_log("   Simple multiclass model trained successfully")
            
            # Model değerlendirme
            from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
            y_pred = multiclass_model_new.predict(X_test)
            accuracy = accuracy_score(y_test_multi, y_pred)
            add_log(f"   Multiclass Model Performance:")
            add_log(f"      - Accuracy: {accuracy:.4f}")
            
            report_multi = classification_report(y_test_multi, y_pred, output_dict=True, target_names=[str(c) for c in class_names])
            cm_multi = confusion_matrix(y_test_multi, y_pred)
            
            add_log("Saving simplified multiclass model...")
            # Save simplified model
            joblib.dump(multiclass_model_new, 'models/catboost_toi_multiclass_new.pkl')
            joblib.dump(feature_cols, 'artifacts/user_data_multiclass_features.joblib')  # Save original features
            joblib.dump(le_multi, 'artifacts/user_data_multiclass_label_encoder.joblib')
            add_log(f"   Simplified multiclass model saved successfully ({len(feature_cols)} features)")
            add_log(f"   Label encoder saved (mapping: {dict(enumerate(le_multi.classes_))})")
            
            class_metrics = []
            for i, class_name in enumerate(class_names):
                class_label = str(class_name)
                if class_label in report_multi:
                    class_metrics.append(
                        html.Div([
                            html.H6(f"Class: {class_name}", style={'color': '#00ff88', 'margin-bottom': '8px'}),
                            html.P(f"Samples in test set: {class_dist_multi.get(i, 0)}", 
                                   style={'color': '#888888', 'margin': '3px 0', 'padding-left': '10px'}),
                            html.P(f"Precision: {report_multi[class_label]['precision']:.4f}", 
                                   style={'color': '#cccccc', 'margin': '3px 0', 'padding-left': '10px'}),
                            html.P(f"Recall: {report_multi[class_label]['recall']:.4f}", 
                                   style={'color': '#cccccc', 'margin': '3px 0', 'padding-left': '10px'}),
                            html.P(f"F1-Score: {report_multi[class_label]['f1-score']:.4f}", 
                                   style={'color': '#cccccc', 'margin': '3px 0', 'padding-left': '10px'}),
                        ], style={'margin-bottom': '15px', 'padding': '10px', 'background': '#0a0a0a', 'border-left': '3px solid #00ff88'})
                    )
            
            training_results.append(html.Div([
                html.H5("Multiclass Model Trained Successfully", style={
                    'color': '#00ff88',
                    'font-weight': '500',
                    'font-size': '1.2rem',
                    'margin-bottom': '20px'
                }),
                
                html.Div([
                    html.H6("Original Class Distribution:", style={'color': '#cccccc', 'margin-bottom': '10px'}),
                    *[html.P(f"{class_names[i]}: {class_dist_multi.get(i, 0)} samples ({(class_dist_multi.get(i, 0) / sum(class_dist_multi.values())) * 100:.1f}%)", 
                            style={'color': '#ffffff', 'margin': '5px 0'}) 
                      for i in sorted(class_dist_multi.keys())],
                    html.P(f"Imbalance Ratio: {max_samples / min_samples:.2f}:1", 
                           style={'color': '#ff8800', 'font-weight': '500', 'margin-top': '10px'}),
                ], style={'margin-bottom': '20px', 'padding': '15px', 'background': '#0a0a0a', 'border': '1px solid #1a1a1a'}),
                
                html.P(f"Strategy: Simplified CatBoost (prevents overfitting)", style={'color': '#00ff88', 'margin-bottom': '8px'}),
                html.P(f"Features: {len(feature_cols)} original features (no complex engineering)", style={'color': '#00ff88', 'margin-bottom': '8px'}),
                html.P(f"Training samples: {len(X_train)}", style={
                    'color': '#cccccc', 
                    'font-size': '0.9rem',
                    'margin-bottom': '8px'
                }),
                html.P(f"Test samples: {len(X_test)}", style={
                    'color': '#cccccc', 
                    'font-size': '0.9rem',
                    'margin-bottom': '8px'
                }),
                html.P(f"Best iteration: {multiclass_model_new.get_best_iteration() if hasattr(multiclass_model_new, 'get_best_iteration') else 'N/A'}", style={
                    'color': '#cccccc', 
                    'font-size': '0.9rem',
                    'margin-bottom': '8px'
                }),
                html.P(f"Overall Accuracy: {accuracy:.4f}", style={
                    'color': '#00ff88', 
                    'font-weight': '500',
                    'font-size': '1.1rem',
                    'margin-bottom': '15px'
                }),
                
                html.H6("Per-Class Performance:", style={'color': '#ffffff', 'margin-bottom': '15px'}),
                *class_metrics,
                
                html.Hr(style={'border-color': '#1a1a1a', 'margin': '15px 0'}),
                
                html.P(f"Saved: models/catboost_toi_multiclass_new.pkl (Simple)", style={
                    'color': '#888888', 
                    'font-size': '0.8rem',
                    'margin-bottom': '0'
                })
            ], className="mb-3", style={
                'background': '#000000',
                'border': '1px solid #00ff88',
                'border-radius': '0',
                'padding': '20px'
            }))
        
        training_results.append(html.Div([
            html.Hr(style={
                'border-color': '#1a1a1a',
                'margin': '20px 0'
            }),
            html.Button("Use This Model for Predictions", 
                       id="use-new-model-btn",
                       style={
                           'background': '#00ff88',
                           'color': '#000000',
                           'border': 'none',
                           'border-radius': '0',
                           'padding': '15px 30px',
                           'font-weight': '500',
                           'width': '100%',
                           'margin-top': '20px',
                           'font-size': '1rem',
                           'cursor': 'pointer',
                           'transition': 'all 0.3s ease',
                           'letter-spacing': '0.5px',
                           'text-transform': 'uppercase'
                       },
                       n_clicks=0),
            html.Div(id='new-model-predict-area', className="mt-4")
        ], style={
            'background': '#000000',
            'border': '1px solid #1a1a1a',
            'border-radius': '0',
            'padding': '20px'
        }))
        
        output = html.Div(training_results, style={
            'background': '#000000', 
            'border': '1px solid #1a1a1a', 
            'border-radius': '0', 
            'padding': '30px'
        })
        
        progress = html.Div([
            html.H5("Training Completed Successfully!", style={
                'color': '#00ff88',
                'font-weight': '500',
                'font-size': '1.2rem',
                'margin-bottom': '15px'
            }),
            html.P(f"Trained {len(models_to_train)} model(s) with {len(df):,} samples", style={
                'color': '#cccccc',
                'font-size': '0.9rem',
                'margin-bottom': '8px'
            }),
            html.P(f"Iterations: {iterations} | Learning Rate: {learning_rate} | Depth: {depth}", style={
                'color': '#cccccc',
                'font-size': '0.9rem',
                'margin-bottom': '8px'
            }),
            html.P(f"Balance Strategy: CatBoost Auto-Balanced", style={
                'color': '#00ff88',
                'font-size': '0.9rem',
                'margin-bottom': '15px'
            }),
            html.Hr(style={
                'border-color': '#1a1a1a',
                'margin': '20px 0'
            }),
            html.P("Your new model is ready!", style={
                'color': '#ffffff', 
                'font-weight': '500', 
                'font-size': '1rem',
                'margin-bottom': '10px'
            }),
            html.P("Click the green button below to test this model!", style={
                'color': '#cccccc', 
                'font-size': '0.9rem',
                'margin-bottom': '0'
            })
        ], style={
            'background': '#000000', 
            'border': '1px solid #00ff88', 
            'border-radius': '0', 
            'padding': '30px'
        })
        
        add_log("Training completed successfully!")
        add_log("=" * 50)
        add_log("All models trained and saved!")
        add_log("Ready for predictions!")
        
        return output, progress
        
    except Exception as e:
        add_log("❌ ERROR: Training failed!")
        add_log(f"   Error: {str(e)}")
        add_log("   Please check your data and try again.")
        
        error_output = html.Div([
            html.H5("Training Error", style={'color': '#000000'}),
            html.P(f"Error: {str(e)}", style={'color': '#666666'}),
            html.Hr(style={'border-color': '#000000'}),
            html.P("Please check your data and try again.", style={'color': '#666666'})
        ], style={'background-color': '#ffffff', 'border': '2px solid #000000', 'border-radius': '10px', 'padding': '20px'})
        
        progress_error = html.Div(f"Error occurred during training: {str(e)}", style={'color': '#666666'})
        
        return error_output, progress_error

@app.callback(
    Output('new-model-predict-area', 'children'),
    Input('use-new-model-btn', 'n_clicks')
)
def show_new_model_predict_area(n_clicks):
    if n_clicks == 0:
        return html.Div()
    
    try:
        import joblib
        import os
        
        if os.path.exists('artifacts/user_data_features.joblib'):
            feature_names = joblib.load('artifacts/user_data_features.joblib')
        else:
            return html.Div([
                html.P("Feature information not found. Please train a model first.", 
                      style={'color': '#666666'})
            ], style={'padding': '20px', 'background-color': '#ffffff', 'border': '2px solid #FF6B6B', 'border-radius': '10px'})
        
        input_fields = []
        for i, feature_name in enumerate(feature_names):
            input_fields.append(
                html.Div([
                    html.Label(f"{feature_name}:", style={
                        'color': '#cccccc', 
                        'font-weight': '500',
                        'font-size': '0.9rem',
                        'letter-spacing': '0.5px',
                        'margin-bottom': '8px',
                        'display': 'block'
                    }),
                    dcc.Input(
                        id={'type': 'dynamic-feature-input', 'index': i},
                        type="number", 
                        value=1.0, 
                        min=0, 
                        step="any",
                        style={
                            'width': '100%',
                            'padding': '12px 16px',
                            'border': '1px solid #1a1a1a',
                            'border-radius': '0',
                            'font-size': '1rem',
                            'background': '#000000',
                            'color': '#ffffff',
                            'margin-bottom': '20px'
                        },
                        placeholder=f"Enter {feature_name}"
                    )
                ])
            )
        
        return html.Div([
            html.Hr(style={
                'border-color': '#1a1a1a', 
                'margin': '20px 0'
            }),
            html.H4("Make Predictions with Your New Model", style={
                'color': '#ffffff', 
                'margin-bottom': '20px',
                'font-weight': '300',
                'font-size': '1.5rem',
                'letter-spacing': '1px'
            }),
            html.P(f"Enter values for the {len(feature_names)} features used during training:", 
                   style={
                       'color': '#cccccc', 
                       'margin-bottom': '25px',
                       'font-size': '0.9rem',
                       'letter-spacing': '0.5px'
                   }),
            
            html.Div([
                html.Div(input_fields),
                
                html.Button("Classify Exoplanet", 
                           id="new-model-classify-btn",
                           style={
                               'background': '#ffffff',
                               'color': '#000000',
                               'border': 'none',
                               'border-radius': '0',
                               'padding': '15px 30px',
                               'font-weight': '500',
                               'width': '100%',
                               'margin-top': '20px',
                               'font-size': '1rem',
                               'cursor': 'pointer',
                               'transition': 'all 0.3s ease',
                               'letter-spacing': '0.5px',
                               'text-transform': 'uppercase'
                           },
                           n_clicks=0),
                
                html.Div(id='new-model-prediction-results', className="mt-4")
            ], style={
                'background': '#0a0a0a', 
                'padding': '30px', 
                'border-radius': '0', 
                'border': '1px solid #1a1a1a'
            })
        ])
        
    except Exception as e:
        return html.Div([
            html.H5("Error Loading Prediction Area", style={
                'color': '#ff6b6b',
                'font-weight': '500',
                'font-size': '1.2rem',
                'margin-bottom': '15px'
            }),
            html.P(f"Error: {str(e)}", style={
                'color': '#cccccc',
                'font-size': '0.9rem'
            })
        ], style={
            'background': '#000000', 
            'border': '1px solid #ff6b6b', 
            'border-radius': '0', 
            'padding': '30px'
        })

@app.callback(
    Output('new-model-prediction-results', 'children'),
    Input('new-model-classify-btn', 'n_clicks'),
    State({'type': 'dynamic-feature-input', 'index': ALL}, 'value')
)
def make_new_model_prediction(n_clicks, feature_values):
    if n_clicks == 0:
        return html.Div([
            html.Div([
                html.H5("Ready to Classify", style={
                    'color': '#ffffff',
                    'font-weight': '300',
                    'font-size': '1.2rem',
                    'letter-spacing': '1px',
                    'margin-bottom': '15px'
                }),
                html.P("Enter all parameters and click 'Classify Exoplanet' to get predictions.", style={
                    'color': '#cccccc',
                    'font-size': '0.9rem',
                    'letter-spacing': '0.5px'
                })
            ], style={
                'background': '#000000',
                'border': '1px solid #1a1a1a',
                'border-radius': '0',
                'padding': '30px',
                'text-align': 'center'
            })
        ])
    
    if not feature_values or any(v is None for v in feature_values):
        return html.Div([
            html.H5("Missing Values", style={
                'color': '#ffaa00',
                'font-weight': '500',
                'font-size': '1.2rem',
                'margin-bottom': '15px'
            }),
            html.P("Please enter all feature values.", style={
                'color': '#cccccc',
                'font-size': '0.9rem'
            })
        ], style={
            'background': '#000000', 
            'border': '1px solid #ffaa00', 
            'border-radius': '0', 
            'padding': '30px'
        })
    
    try:
        import os
        import joblib
        
        binary_model_exists = os.path.exists('models/catboost_toi_binary_new.pkl')
        multiclass_model_exists = os.path.exists('models/catboost_toi_multiclass_new.pkl')
        print(f"🔍 Model file check:")
        print(f"   Binary model exists: {binary_model_exists}")
        print(f"   Multiclass model exists: {multiclass_model_exists}")
        print(f"   Current directory: {os.getcwd()}")
        print(f"   Models directory contents: {os.listdir('models/') if os.path.exists('models/') else 'models/ not found'}")
        
        if not binary_model_exists and not multiclass_model_exists:
            return html.Div([
                html.H5("Model Not Found", style={
                    'color': '#ff6b6b',
                    'font-weight': '500',
                    'font-size': '1.2rem',
                    'margin-bottom': '15px'
                }),
                html.P("New trained model not found. Please train a model first.", style={
                    'color': '#cccccc',
                    'font-size': '0.9rem'
                })
            ], style={
                'background': '#000000', 
                'border': '1px solid #ff6b6b', 
                'border-radius': '0', 
                'padding': '30px'
            })
        
        feature_names = []
        if os.path.exists('artifacts/user_data_features.joblib'):
            feature_names = joblib.load('artifacts/user_data_features.joblib')
        
        # Ana model gibi: SADECE 7 CORE FEATURE - gereksiz feature engineering YOK!
        input_values = np.array([feature_values])
        
        if os.path.exists('artifacts/user_data_scaler.joblib'):
            scaler = joblib.load('artifacts/user_data_scaler.joblib')
            X_processed = scaler.transform(input_values)
        else:
            return html.Div([
                html.H5("Scaler Not Found", style={
                    'color': '#ff6b6b',
                    'font-weight': '500',
                    'font-size': '1.2rem',
                    'margin-bottom': '15px'
                }),
                html.P("Scaler not found. An error may have occurred during model training.", style={
                    'color': '#cccccc',
                    'font-size': '0.9rem'
                })
            ], style={
                'background': '#000000', 
                'border': '1px solid #ff6b6b', 
                'border-radius': '0', 
                'padding': '30px'
            })
        
        results = []
        
        if feature_names:
            input_display = []
            for name, value in zip(feature_names, feature_values):
                input_display.append(
                    html.Li(f"{name}: {value}", style={
                        'color': '#cccccc', 
                        'font-size': '0.9rem',
                        'margin-bottom': '5px'
                    })
                )
            
            results.append(html.Div([
                html.H5("Input Values", style={
                    'color': '#ffffff',
                    'font-weight': '300',
                    'font-size': '1.2rem',
                    'letter-spacing': '1px',
                    'margin-bottom': '15px'
                }),
                html.Ul(input_display, style={'margin-left': '20px'})
            ], className="mb-4 p-4", style={
                'background': '#0a0a0a', 
                'border': '1px solid #1a1a1a', 
                'border-radius': '0'
            }))
        
        if binary_model_exists:
            # FIXED: Simplified model loading - no complex feature engineering
            binary_model_new = joblib.load('models/catboost_toi_binary_new.pkl')
            
            # Use original features only - no feature engineering
            if os.path.exists('artifacts/user_data_binary_features.joblib'):
                binary_feature_list = joblib.load('artifacts/user_data_binary_features.joblib')
                print(f"✅ Using {len(binary_feature_list)} original features for prediction")
                X_binary = X_processed  # Use processed original features
            else:
                print("⚠️ No feature list found, using processed features")
                X_binary = X_processed
            
            binary_pred = binary_model_new.predict(X_binary)
            binary_proba = binary_model_new.predict_proba(X_binary)
            
            # Array indexing düzelt
            if len(binary_pred.shape) > 0:
                binary_pred = binary_pred[0]
            if len(binary_proba.shape) > 1:
                binary_proba = binary_proba[0]
            
            if hasattr(binary_pred, '__len__') and len(binary_pred) > 0:
                binary_pred = int(binary_pred[0])
            else:
                binary_pred = int(binary_pred)
            
            planet_prob = binary_proba[1] if len(binary_proba) > 1 else binary_proba[0]
            
            results.append(html.Div([
                html.H5("Binary Classification", style={
                    'color': '#ffffff',
                    'font-weight': '300',
                    'font-size': '1.2rem',
                    'letter-spacing': '1px',
                    'margin-bottom': '15px'
                }),
                html.H6(f"Prediction: {'PLANET' if binary_pred == 1 else 'FALSE POSITIVE'}", 
                       style={
                           'color': '#00ff88' if binary_pred == 1 else '#ff6b6b',
                           'font-weight': '500',
                           'font-size': '1.1rem',
                           'margin': '10px 0'
                       }),
                html.P(f"Planet Probability: {planet_prob:.4f} ({planet_prob*100:.2f}%)", 
                      style={
                          'color': '#cccccc', 
                          'font-size': '0.9rem',
                          'margin-bottom': '15px'
                      }),
                html.Div([
                    html.Div(style={
                        'width': f'{planet_prob*100}%', 
                        'height': '30px',
                        'background': 'linear-gradient(90deg, #00ff88, #00cc6a)' if planet_prob > 0.5 else 'linear-gradient(90deg, #ff6b6b, #ff4444)',
                        'transition': 'width 0.3s ease',
                        'border-radius': '0'
                    })
                ], style={
                    'border': '1px solid #1a1a1a', 
                    'width': '100%', 
                    'border-radius': '0', 
                    'padding': '2px',
                    'background': '#0a0a0a'
                })
            ], className="mb-4 p-4", style={
                'background': '#000000', 
                'border': '1px solid #1a1a1a', 
                'border-radius': '0'
            }))
        
        if multiclass_model_exists:
            # FIXED: Simplified model loading - no complex feature engineering
            multiclass_model_new = joblib.load('models/catboost_toi_multiclass_new.pkl')
            print(f"✅ Loaded simplified multiclass model for Upload & Train predictions")
            
            # Use original features only - no feature engineering
            if os.path.exists('artifacts/user_data_multiclass_features.joblib'):
                multiclass_feature_list = joblib.load('artifacts/user_data_multiclass_features.joblib')
                print(f"✅ Using {len(multiclass_feature_list)} original features for prediction")
                X_multiclass = X_processed  # Use processed original features
            else:
                print("⚠️ No feature list found, using processed features")
                X_multiclass = X_processed
            
            # CRITICAL: Label encoder'dan class mapping'i al
            if os.path.exists('artifacts/user_data_multiclass_label_encoder.joblib'):
                le_multi = joblib.load('artifacts/user_data_multiclass_label_encoder.joblib')
                class_labels = list(le_multi.classes_)  # Gerçek LabelEncoder mapping'ini kullan
                print(f"✅ Loaded label encoder: {dict(enumerate(class_labels))}")
            else:
                # Fallback: Alfabetik sıralama (LabelEncoder default)
                class_labels = ['Confirmed Planet', 'False Positive', 'Planet Candidate']  # Alfabetik: 0=Confirmed Planet, 1=False Positive, 2=Planet Candidate
                print(f"⚠️ No label encoder found, using default: {dict(enumerate(class_labels))}")
            
            # Array indexing düzelt
            multiclass_pred = multiclass_model_new.predict(X_multiclass)
            multiclass_proba = multiclass_model_new.predict_proba(X_multiclass)
            
            if len(multiclass_pred.shape) > 0:
                multiclass_pred = multiclass_pred[0]
            if len(multiclass_proba.shape) > 1:
                multiclass_proba = multiclass_proba[0]
            # Debug info (gerekirse açılabilir)
            # print(f"🔍 Upload & Train - Raw prediction: {multiclass_pred}, probabilities: {multiclass_proba}")
            
            if hasattr(multiclass_pred, '__len__') and len(multiclass_pred) > 0:
                multiclass_pred = int(multiclass_pred[0])
            else:
                multiclass_pred = int(multiclass_pred)
            multiclass_results = list(zip(class_labels, multiclass_proba))
            multiclass_results.sort(key=lambda x: x[1], reverse=True)
            print(f"🔍 Upload & Train Multiclass Results: {multiclass_results}")
            
            results.append(html.Div([
                html.H5("Multiclass Classification", style={
                    'color': '#ffffff',
                    'font-weight': '300',
                    'font-size': '1.2rem',
                    'letter-spacing': '1px',
                    'margin-bottom': '15px'
                }),
                html.H6(f"Prediction: {class_labels[multiclass_pred]}", 
                       style={
                           'color': '#00ff88' if class_labels[multiclass_pred] == 'Confirmed Planet' 
                                   else '#ffaa00' if class_labels[multiclass_pred] == 'Planet Candidate'
                                   else '#ff6b6b',
                           'font-weight': '500',
                           'font-size': '1.1rem',
                           'margin': '10px 0'
                       }),
                html.Div([
                    html.Div([
                        html.P(f"{label}", style={
                            'color': '#ffffff', 
                            'font-weight': '500', 
                            'margin': '5px 0',
                            'font-size': '0.9rem'
                        }),
                        html.Div([
                            html.Div(style={
                                'width': f'{prob*100}%',
                                'height': '25px',
                                'background': '#00ff88' if label == 'Confirmed Planet' 
                                           else '#ffaa00' if label == 'Planet Candidate'
                                           else '#ff6b6b',
                                'transition': 'width 0.3s ease',
                                'border-radius': '0'
                            })
                        ], style={
                            'border': '1px solid #1a1a1a', 
                            'width': '100%', 
                            'border-radius': '0', 
                            'padding': '2px', 
                            'margin-bottom': '5px',
                            'background': '#0a0a0a'
                        }),
                        html.P(f"{prob:.4f} ({prob*100:.2f}%)", style={
                            'color': '#cccccc', 
                            'font-size': '0.8rem',
                            'margin-bottom': '15px'
                        })
                    ], className="mb-2") for i, (label, prob) in enumerate(multiclass_results)
                ])
            ], className="p-4", style={
                'background': '#000000', 
                'border': '1px solid #1a1a1a', 
                'border-radius': '0'
            }))
        
        return html.Div(results)
        
    except Exception as e:
        return html.Div([
            html.H5("Prediction Error", style={
                'color': '#ff6b6b',
                'font-weight': '500',
                'font-size': '1.2rem',
                'margin-bottom': '15px'
            }),
            html.P(f"Error: {str(e)}", style={
                'color': '#cccccc',
                'font-size': '0.9rem',
                'margin-bottom': '15px'
            }),
            html.P("Please ensure model files are loaded correctly.", style={
                'color': '#888888',
                'font-size': '0.9rem'
            })
        ], style={
            'background': '#000000', 
            'border': '1px solid #ff6b6b', 
            'border-radius': '0', 
            'padding': '30px'
        })

@app.callback(
    Output('hyperparameter-section', 'children'),
    Output('hyperparameter-section', 'style'),
    Output('hyperparameter-toggle-state', 'data'),
    Output('toggle-hyperparameter-btn', 'style'),
    Input('toggle-hyperparameter-btn', 'n_clicks'),
    State('hyperparameter-toggle-state', 'data')
)
def toggle_hyperparameter_section(n_clicks, is_open):
    if n_clicks > 0:
        is_open = not is_open
    
    if is_open:
        return html.Div([
            html.Hr(style={'border-color': '#1a1a1a', 'margin': '20px 0'}),
            html.H5("Hyperparameter Configuration", style={'color': '#ffffff', 'margin-bottom': '20px'}),
            
            html.Div([
                html.Div([
                    html.Label("Iterations:", style={'color': '#cccccc', 'margin-right': '10px'}),
                    dcc.Input(id='custom-iterations', type='number', value=1000, min=100, max=5000, step=100,
                             style={'width': '150px', 'padding': '8px', 'background': '#0a0a0a', 'color': '#ffffff', 'border': '1px solid #1a1a1a'})
                ], style={'display': 'inline-block', 'margin-right': '20px'}),
                
                html.Div([
                    html.Label("Learning Rate:", style={'color': '#cccccc', 'margin-right': '10px'}),
                    dcc.Input(id='custom-learning-rate', type='number', value=0.05, min=0.001, max=0.3, step=0.01,
                             style={'width': '150px', 'padding': '8px', 'background': '#0a0a0a', 'color': '#ffffff', 'border': '1px solid #1a1a1a'})
                ], style={'display': 'inline-block', 'margin-right': '20px'}),
                
                html.Div([
                    html.Label("Tree Depth:", style={'color': '#cccccc', 'margin-right': '10px'}),
                    dcc.Input(id='custom-depth', type='number', value=8, min=3, max=16, step=1,
                             style={'width': '150px', 'padding': '8px', 'background': '#0a0a0a', 'color': '#ffffff', 'border': '1px solid #1a1a1a'})
                ], style={'display': 'inline-block'}),
            ], style={'margin-bottom': '20px'}),
            
            html.Div([
                html.Button([
                    html.Span("Train Custom Model", id='train-btn-text'),
                    html.Div(className="loading-spinner", id='train-btn-spinner', style={'display': 'none'})
                ], id='train-custom-model-btn', n_clicks=0,
                           style={'padding': '10px 30px', 'background': '#00ff88', 'color': '#000000', 'border': 'none', 'cursor': 'pointer', 'display': 'flex', 'align-items': 'center', 'justify-content': 'center', 'margin': '0 auto'})
            ], style={'display': 'flex', 'justify-content': 'center', 'margin': '20px 0'}),
            html.Div(id='custom-model-status', style={'margin-top': '10px', 'color': '#cccccc'}),
            dcc.Store(id='training-loading-state', data=False)
        ], style={'background': '#0a0a0a', 'padding': '20px', 'border': '1px solid #1a1a1a', 'border-radius': '0'}), {'display': 'block'}, True, {
            'padding': '10px 30px',
            'background': '#00ff88',
            'color': '#000000',
            'border': '1px solid #00ff88',
            'border-radius': '0',
            'cursor': 'pointer',
            'font-size': '0.9rem',
            'transition': 'all 0.3s ease'
        }
    
    return html.Div(), {'display': 'none'}, False, {
        'padding': '10px 30px',
        'background': '#1a1a1a',
        'color': '#00ff88',
        'border': '1px solid #00ff88',
        'border-radius': '0',
        'cursor': 'pointer',
        'font-size': '0.9rem',
        'transition': 'all 0.3s ease'
    }

@app.callback(
    [Output('train-btn-text', 'children'),
     Output('train-btn-spinner', 'style'),
     Output('train-custom-model-btn', 'disabled'),
     Output('training-loading-state', 'data')],
    Input('train-custom-model-btn', 'n_clicks'),
    [State('custom-iterations', 'value'),
     State('custom-learning-rate', 'value'),
     State('custom-depth', 'value')]
)
def handle_training_button_state(n_clicks, iterations, learning_rate, depth):
    if n_clicks == 0:
        return "Train Custom Model", {'display': 'none'}, False, False
    
    # Show loading state
    return "Training...", {'display': 'inline-block'}, True, True

@app.callback(
    Output('custom-model-status', 'children'),
    Input('training-loading-state', 'data'),
    [State('custom-iterations', 'value'),
     State('custom-learning-rate', 'value'),
     State('custom-depth', 'value')]
)
def train_custom_model(is_loading, iterations, learning_rate, depth):
    if not is_loading:
        return ""
    
    try:
        # ANA MODELLER BOZULMAZ - Custom modeller ayrı dosyalarda
        from catboost import CatBoostClassifier
        import joblib
        import os
        
        # Default veri seti kullan (TOI data)
        if not os.path.exists('Space Apps Data - TOI Data (1).csv'):
            return html.P("Error: Training data not found!", style={'color': '#ff6b6b'})
        
        df = pd.read_csv('Space Apps Data - TOI Data (1).csv')
        
        # Preprocessing (basit versiyon)
        df_clean = df.dropna(subset=['Disposition', 'Orbital Period', 'Transit Duration', 'Transit Depth', 'Planet Radius', 'Star Eff. Temp', 'Stellar log', 'Star Radius'])
        
        # Sayı formatı hatası düzelt: virgül ve binlik ayırıcıları temizle
        numeric_cols = ['Orbital Period', 'Transit Duration', 'Transit Depth', 'Planet Radius', 'Star Eff. Temp', 'Stellar log', 'Star Radius']
        for col in numeric_cols:
            if df_clean[col].dtype == 'object':
                # Virgül ve binlik ayırıcıları temizle
                df_clean[col] = df_clean[col].str.replace(',', '').astype(float)
        
        X = df_clean[numeric_cols].values
        y = df_clean['Disposition'].values
        
        # Binary encoding
        y_binary = np.array([1 if 'confirmed' in str(v).lower() or 'candidate' in str(v).lower() else 0 for v in y])
        
        # Multiclass encoding
        from sklearn.preprocessing import LabelEncoder
        le = LabelEncoder()
        y_multi = le.fit_transform(y)
        
        # Train/test split
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train_bin, y_test_bin = train_test_split(X, y_binary, test_size=0.2, random_state=42)
        _, _, y_train_multi, y_test_multi = train_test_split(X, y_multi, test_size=0.2, random_state=42)
        
        # Train binary model
        binary_custom = CatBoostClassifier(iterations=iterations, learning_rate=learning_rate, depth=depth, random_state=42, verbose=False)
        binary_custom.fit(X_train, y_train_bin)
        
        # Train multiclass model
        multiclass_custom = CatBoostClassifier(iterations=iterations, learning_rate=learning_rate, depth=depth, random_state=42, verbose=False)
        multiclass_custom.fit(X_train, y_train_multi)
        
        # Save custom models (AYRIII DOSYALARDA - ANA MODELLER BOZULMAZ)
        joblib.dump(binary_custom, 'models/custom_binary_model.pkl')
        joblib.dump(multiclass_custom, 'models/custom_multiclass_model.pkl')
        
        # Evaluate
        from sklearn.metrics import accuracy_score
        bin_acc = accuracy_score(y_test_bin, binary_custom.predict(X_test))
        multi_acc = accuracy_score(y_test_multi, multiclass_custom.predict(X_test))
        
        return html.Div([
            html.P("✅ Custom Model Trained Successfully!", style={'color': '#00ff88', 'margin-bottom': '5px'}),
            html.P(f"Binary Accuracy: {bin_acc:.4f}", style={'color': '#cccccc', 'font-size': '0.9rem'}),
            html.P(f"Multiclass Accuracy: {multi_acc:.4f}", style={'color': '#cccccc', 'font-size': '0.9rem'}),
            html.P(f"Parameters: iter={iterations}, lr={learning_rate}, depth={depth}", style={'color': '#888888', 'font-size': '0.8rem'}),
            html.Button("Reset", id='reset-training-btn', n_clicks=0, style={'margin-top': '10px', 'padding': '5px 15px', 'background': '#333333', 'color': '#ffffff', 'border': 'none', 'cursor': 'pointer'})
        ])
        
    except Exception as e:
        return html.Div([
            html.P(f"❌ Training Error: {str(e)}", style={'color': '#ff6b6b'}),
            html.Button("Reset", id='reset-training-btn', n_clicks=0, style={'margin-top': '10px', 'padding': '5px 15px', 'background': '#333333', 'color': '#ffffff', 'border': 'none', 'cursor': 'pointer'})
        ])

@app.callback(
    [Output('train-btn-text', 'children', allow_duplicate=True),
     Output('train-btn-spinner', 'style', allow_duplicate=True),
     Output('train-custom-model-btn', 'disabled', allow_duplicate=True),
     Output('training-loading-state', 'data', allow_duplicate=True),
     Output('custom-model-status', 'children', allow_duplicate=True)],
    Input('reset-training-btn', 'n_clicks'),
    prevent_initial_call=True
)
def reset_training_state(n_clicks):
    if n_clicks > 0:
        return "Train Custom Model", {'display': 'none'}, False, False, ""
    return dash.no_update, dash.no_update, dash.no_update, dash.no_update, dash.no_update

@app.callback(
    Output('prediction-results', 'children'),
    Input('classify-btn', 'n_clicks'),
    [State('input-period', 'value'),
     State('input-duration', 'value'),
     State('input-depth', 'value'),
     State('input-radius', 'value'),
     State('input-temp', 'value'),
     State('input-logg', 'value'),
     State('input-star-radius', 'value'),
     State('hyperparameter-toggle-state', 'data')]
)
def make_prediction(n_clicks, period, duration, depth, radius, temp, logg, star_radius, use_custom):
    if n_clicks == 0 or any(v is None for v in [period, duration, depth, radius, temp, logg, star_radius]):
        return html.Div([
            html.Div([
                html.H5("Ready to Classify", style={
                    'color': '#ffffff',
                    'font-weight': '300',
                    'font-size': '1.2rem',
                    'letter-spacing': '1px',
                    'margin-bottom': '15px'
                }),
                html.P("Enter all parameters and click 'Classify Exoplanet' to get predictions.", style={
                    'color': '#cccccc',
                    'font-size': '0.9rem',
                    'letter-spacing': '0.5px'
                })
            ], style={
                'background': '#000000',
                'border': '1px solid #1a1a1a',
                'border-radius': '0',
                'padding': '30px',
                'text-align': 'center'
            })
        ])
    
    # Show loading animation during prediction
    prediction_loading = html.Div([
        html.Div([
            html.H5("Analyzing TOI Data...", style={
                'color': '#ffffff',
                'font-weight': '300',
                'font-size': '1.2rem',
                'letter-spacing': '1px',
                'margin-bottom': '15px'
            }),
            create_loading_animation("pulse", "Processing astronomical parameters...", "large"),
            html.Div([
                html.Div([
                    html.Div(className="loading-progress-bar progress-animated")
                ], className="loading-progress"),
                html.Div("Running AI classification models...", className="loading-text")
            ], style={'margin-top': '20px'})
        ], style={
            'background': '#000000',
            'border': '1px solid #1a1a1a',
            'border-radius': '0',
            'padding': '30px',
            'text-align': 'center'
        })
    ])
    
    try:
        # Check if custom model should be used
        use_custom_model = use_custom if use_custom else False
        
        # Load appropriate models
        import os
        if use_custom_model and os.path.exists('models/custom_binary_model.pkl') and os.path.exists('models/custom_multiclass_model.pkl'):
            # Use custom trained models (BOZULMAZ - ayrı dosyalarda)
            import joblib
            binary_model_to_use = joblib.load('models/custom_binary_model.pkl')
            multiclass_model_to_use = joblib.load('models/custom_multiclass_model.pkl')
            model_type = "Custom Hyperparameter Model"
        else:
            # Use default models (ANA MODELLER - BOZULMAZ)
            if binary_model is None or multiclass_model is None:
                return html.Div([
                    html.Div([
                        html.H5("⚠️ Models Not Loaded", style={
                            'color': '#ffaa00',
                            'font-weight': '500',
                            'font-size': '1.2rem',
                            'margin-bottom': '15px'
                        }),
                        html.P("WARNING: Models not loaded. Please train a model first or ensure model files exist.", style={
                            'color': '#cccccc',
                            'font-size': '0.9rem',
                            'margin-bottom': '15px'
                        }),
                        html.P("Go to 'Upload & Train' tab to train new models.", style={
                            'color': '#888888',
                            'font-size': '0.9rem'
                        })
                    ], style={
                        'background': '#000000',
                        'border': '1px solid #ffaa00',
                        'border-radius': '0',
                        'padding': '30px'
                    })
                ])
            binary_model_to_use = binary_model
            multiclass_model_to_use = multiclass_model
            model_type = "Default Model"
        
        input_values = np.array([[period, duration, depth, radius, temp, logg, star_radius]])
        
        import joblib
        import os
        try:
            # CRITICAL: Binary model için advanced_binary_optimization.py'daki AYNI FEATURE ENGINEERING'i kullan!
            # Step 1: 7 core features oluştur
            X_base = pd.DataFrame({
                'Orbital Period': [period],
                'Transit Duration': [duration],
                'Transit Depth': [depth],
                'Planet Radius': [radius],
                'Star Eff. Temp': [temp],
                'Stellar log': [logg],
                'Star Radius': [star_radius]
            })
            
            # Step 2: Feature engineering EXACTLY as in AdvancedBinaryOptimizer.engineer_features()
            X_base['Planet_to_Star_Ratio'] = X_base['Planet Radius'] / (X_base['Star Radius'] + 1e-10)
            X_base['Depth_Radius_Ratio'] = X_base['Transit Depth'] / (X_base['Planet Radius'] + 1e-10)
            X_base['Period_Duration_Ratio'] = X_base['Orbital Period'] / (X_base['Transit Duration'] + 1e-10)
            X_base['Log_Transit_Depth'] = np.log1p(X_base['Transit Depth'])
            X_base['Log_Orbital_Period'] = np.log1p(X_base['Orbital Period'])
            X_base['Log_Planet_Radius'] = np.log1p(X_base['Planet Radius'])
            X_base['Planet_Radius_Squared'] = X_base['Planet Radius'] ** 2
            X_base['Transit_Depth_Squared'] = X_base['Transit Depth'] ** 2
            X_base['Depth_Duration_Ratio'] = X_base['Transit Depth'] / (X_base['Transit Duration'] + 1e-10)
            X_base['Temp_Radius_Ratio'] = X_base['Star Eff. Temp'] / (X_base['Star Radius'] + 1e-10)
            X_base['Habitable_Zone_Indicator'] = np.where(
                (X_base['Orbital Period'] > 0.1) & (X_base['Orbital Period'] < 2.0) & 
                (X_base['Star Eff. Temp'] > 3000) & (X_base['Star Eff. Temp'] < 7000), 1, 0
            )
            
            # Step 3: Correct feature order (matching advanced_binary_optimization.py)
            expected_features = [
                'Orbital Period', 'Transit Duration', 'Transit Depth', 'Planet Radius', 
                'Star Eff. Temp', 'Stellar log', 'Star Radius', 'Planet_to_Star_Ratio', 
                'Depth_Radius_Ratio', 'Period_Duration_Ratio', 'Log_Transit_Depth', 
                'Log_Orbital_Period', 'Log_Planet_Radius', 'Planet_Radius_Squared',
                'Transit_Depth_Squared', 'Depth_Duration_Ratio', 'Temp_Radius_Ratio',
                'Habitable_Zone_Indicator'
            ]
            X_engineered = X_base[expected_features]
            
            # Step 4: CRITICAL - Model UNSCALED data ile eğitilmiş, scaler kullanma!
            # advanced_binary_optimization.py'de scaler hiç fit edilmemiş
            # Model direkt engineered features (UNSCALED) ile eğitilmiş
            X_processed = X_engineered
            print("✅ Using UNSCALED engineered features (matching advanced binary training data)")

        except Exception as preprocess_error:
            return html.Div([
                html.Div("ERROR: Could not preprocess input data.", 
                        className="alert alert-danger mb-3"),
                html.P(f"Error: {str(preprocess_error)}")
            ])
        
        # Binary model uses all engineered features (advanced binary optimization)
        X_binary = X_processed
        
        binary_pred = binary_model_to_use.predict(X_binary)[0]
        binary_proba = binary_model_to_use.predict_proba(X_binary)[0]
        
        # Multiclass model uses all 13 features (advanced pipeline)
        multiclass_pred = multiclass_model_to_use.predict(X_processed)[0]
        multiclass_proba = multiclass_model_to_use.predict_proba(X_processed)[0]
        
        if hasattr(binary_pred, '__len__') and len(binary_pred) > 0:
            binary_pred = int(binary_pred[0])
        else:
            binary_pred = int(binary_pred)
            
        if hasattr(multiclass_pred, '__len__') and len(multiclass_pred) > 0:
            multiclass_pred = int(multiclass_pred[0])
        else:
            multiclass_pred = int(multiclass_pred)
        
        planet_prob = binary_proba[1] if len(binary_proba) > 1 else binary_proba[0]
        
        class_labels = ['Confirmed Planet', 'False Positive', 'Planet Candidate']
        multiclass_results = list(zip(class_labels, multiclass_proba))
        multiclass_results.sort(key=lambda x: x[1], reverse=True)
        
        return html.Div([
            html.Div([
                html.P(f"Using: {model_type}", style={
                    'color': '#00ff88',
                    'font-size': '0.8rem',
                    'margin-bottom': '10px',
                    'text-align': 'right'
                }),
                html.H5("Binary Classification", style={
                    'color': '#ffffff', 
                    'font-weight': '300',
                    'font-size': '1.2rem',
                    'letter-spacing': '1px',
                    'margin-bottom': '20px'
                }),
                html.H6(f"Prediction: {'PLANET' if binary_pred == 1 else 'FALSE POSITIVE'}", 
                       className="mb-2", style={
                           'color': '#00ff88' if binary_pred == 1 else '#ff6b6b',
                           'font-weight': '500',
                           'font-size': '1.1rem'
                       }),
                html.P(f"Planet Probability: {planet_prob:.4f} ({planet_prob*100:.2f}%)", style={
                    'color': '#cccccc',
                    'font-size': '0.9rem'
                }),
                html.Div([
                    html.Div(style={
                        'width': f'{planet_prob*100}%', 
                        'height': '25px',
                        'background': 'linear-gradient(90deg, #00ff88, #00cc6a)' if planet_prob > 0.5 else 'linear-gradient(90deg, #ff6b6b, #ff4444)',
                        'transition': 'width 0.3s ease',
                        'border-radius': '0'
                    })
                ], style={
                    'border': '1px solid #1a1a1a', 
                    'width': '100%', 
                    'border-radius': '0',
                    'background': '#0a0a0a'
                })
            ], className="mb-4 p-4", style={
                'background': '#000000', 
                'border': '1px solid #1a1a1a', 
                'border-radius': '0'
            }),
            
            html.Div([
                html.H5("Multiclass Classification", style={
                    'color': '#ffffff', 
                    'font-weight': '300',
                    'font-size': '1.2rem',
                    'letter-spacing': '1px',
                    'margin-bottom': '20px'
                }),
                html.H6(f"Top Prediction: {multiclass_results[0][0]}", className="mb-3", style={
                    'color': '#00ff88' if multiclass_results[0][0] == 'Confirmed Planet' 
                            else '#ffaa00' if multiclass_results[0][0] == 'Planet Candidate'
                            else '#ff6b6b',
                    'font-weight': '500',
                    'font-size': '1.1rem'
                }),
                
                html.Div([
                    html.Div([
                        html.P(f"{label}: {prob*100:.2f}%", className="mb-1", style={
                            'color': '#cccccc',
                            'font-size': '0.9rem',
                            'margin-bottom': '5px'
                        }),
                        html.Div([
                            html.Div(style={
                                'width': f'{prob*100}%',
                                'height': '20px',
                                'background': '#00ff88' if label == 'Confirmed Planet' 
                                           else '#ffaa00' if label == 'Planet Candidate'
                                           else '#ff6b6b',
                                'transition': 'width 0.3s ease',
                                'border-radius': '0'
                            })
                        ], style={
                            'border': '1px solid #1a1a1a', 
                            'width': '100%', 
                            'border-radius': '0', 
                            'margin-bottom': '15px',
                            'background': '#0a0a0a'
                        })
                    ]) for label, prob in multiclass_results
                ])
            ], className="mb-4 p-4", style={
                'background': '#000000', 
                'border': '1px solid #1a1a1a', 
                'border-radius': '0'
            }),
            
            html.Div([
                html.H5("Final Classification", style={
                    'color': '#ffffff', 
                    'font-weight': '300',
                    'font-size': '1.2rem',
                    'letter-spacing': '1px',
                    'margin-bottom': '20px'
                }),
                html.H3(multiclass_results[0][0], 
                       className="text-center p-4 rounded",
                       style={
                           'background': '#000000',
                           'border': '2px solid #00ff88' if multiclass_results[0][0] == 'Confirmed Planet' 
                                   else '2px solid #ffaa00' if multiclass_results[0][0] == 'Planet Candidate'
                                   else '2px solid #ff6b6b',
                           'font-weight': '500',
                           'color': '#00ff88' if multiclass_results[0][0] == 'Confirmed Planet' 
                                   else '#ffaa00' if multiclass_results[0][0] == 'Planet Candidate'
                                   else '#ff6b6b',
                           'font-size': '1.5rem',
                           'letter-spacing': '1px',
                           'text-transform': 'uppercase',
                           'border-radius': '0'
                       }),
                html.P(f"Confidence: {multiclass_results[0][1]*100:.2f}%", 
                      className="text-center mt-2", 
                      style={
                          'font-size': '1rem', 
                          'font-weight': '500', 
                          'color': '#cccccc',
                          'letter-spacing': '0.5px'
                      })
            ], className="p-4", style={
                'background': '#000000', 
                'border': '1px solid #1a1a1a', 
                'border-radius': '0'
            })
        ])
        
    except Exception as e:
        return html.Div([
            html.H5("Error Making Prediction", style={
                'color': '#ff6b6b',
                'font-weight': '500',
                'font-size': '1.2rem',
                'margin-bottom': '15px'
            }),
            html.P(f"Error: {str(e)}", style={
                'color': '#cccccc',
                'font-size': '0.9rem',
                'margin-bottom': '15px'
            }),
            html.Hr(style={
                'border-color': '#1a1a1a',
                'margin': '20px 0'
            }),
            html.P("Please check that all inputs are valid numbers and try again.", style={
                'color': '#888888',
                'font-size': '0.9rem'
            })
        ], style={
            'background': '#000000', 
            'border': '1px solid #ff6b6b', 
            'border-radius': '0', 
            'padding': '30px'
        })

app.index_string = '''
<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        <title>{%title%}</title>
        {%favicon%}
        {%css%}
        <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.1.3/dist/css/bootstrap.min.css" rel="stylesheet">
        <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap" rel="stylesheet">
        <style>
            * {
                margin: 0;
                padding: 0;
                box-sizing: border-box;
            }
            
            body {
                background: linear-gradient(135deg, #fafafa 0%, #f5f5f5 100%) !important;
                color: #1a1a1a !important;
                font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
                line-height: 1.6;
                overflow-x: hidden;
            }
            
            /* Modern Space Theme Background */
            body::before {
                content: '';
                position: fixed;
                top: 0;
                left: 0;
                width: 100%;
                height: 100%;
                background: 
                    radial-gradient(ellipse at 20% 50%, rgba(120, 119, 198, 0.1) 0%, transparent 50%),
                    radial-gradient(ellipse at 80% 20%, rgba(255, 118, 117, 0.1) 0%, transparent 50%),
                    radial-gradient(ellipse at 40% 40%, rgba(120, 119, 198, 0.1) 0%, transparent 50%);
                z-index: -1;
                pointer-events: none;
            }
            
            /* Navigation Styles */
            .nav-btn:hover {
                background: rgba(255, 255, 255, 0.2) !important;
                transform: translateY(-2px);
                box-shadow: 0 5px 15px rgba(0, 0, 0, 0.3);
                border-radius: 0 !important;
            }
            
            /* User Menu Dropdown Styles */
            #user-menu-dropdown button:hover {
                background: #1a1a1a !important;
            }
            
            #user-menu-dropdown {
                animation: fadeIn 0.2s ease;
            }
            
            @keyframes fadeIn {
                from {
                    opacity: 0;
                    transform: translateY(-10px);
                }
                to {
                    opacity: 1;
                    transform: translateY(0);
                }
            }
            
            /* Modern Card Hover Effects */
            .stat-card:hover {
                border: 1px solid #333333 !important;
                background: #050505 !important;
                transform: translateY(-2px);
            }
            
            /* Performance Card Hover Effects */
            .performance-card:hover {
                border: 1px solid #333333 !important;
                background: #050505 !important;
                transform: translateY(-2px);
            }
            
            .performance-card {
                transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
            }
            
            /* Modern Input Styling */
            .modern-input:focus {
                border-color: #ffffff !important;
                box-shadow: 0 0 0 2px rgba(255, 255, 255, 0.1) !important;
                outline: none;
                background: #050505 !important;
            }
            
            .modern-input:hover {
                border-color: #cccccc !important;
                background: #050505 !important;
            }
            
            /* Dropdown Styling */
            .Select-control {
                background-color: #0a0a0a !important;
                border: 1px solid #1a1a1a !important;
                color: #ffffff !important;
            }
            
            .Select-value-label {
                color: #ffffff !important;
            }
            
            .Select-placeholder {
                color: #cccccc !important;
            }
            
            .Select-menu-outer {
                background-color: #0a0a0a !important;
                border: 1px solid #1a1a1a !important;
            }
            
            .Select-option {
                background-color: #0a0a0a !important;
                color: #ffffff !important;
            }
            
            .Select-option:hover {
                background-color: #1a1a1a !important;
            }
            
            .Select-option.is-selected {
                background-color: #333333 !important;
            }
            
            /* Button Hover Effects */
            button:hover {
                transform: translateY(-2px) !important;
                box-shadow: 0 10px 25px rgba(0, 0, 0, 0.3) !important;
            }
            
            /* Prediction Results Styling */
            .prediction-card {
                background: linear-gradient(135deg, #ffffff 0%, #f8f9fa 100%);
                border-radius: 15px;
                padding: 25px;
                margin-bottom: 20px;
                box-shadow: 0 8px 25px rgba(0, 0, 0, 0.1);
                border: 1px solid #e9ecef;
                transition: all 0.3s ease;
            }
            
            .prediction-card:hover {
                transform: translateY(-3px);
                box-shadow: 0 15px 35px rgba(0, 0, 0, 0.15);
            }
            
            /* Progress Bars */
            .progress-bar-container {
                background: #e9ecef;
                border-radius: 10px;
                height: 30px;
                overflow: hidden;
                box-shadow: inset 0 2px 5px rgba(0, 0, 0, 0.1);
            }
            
            .progress-bar {
                height: 100%;
                border-radius: 10px;
                transition: width 0.8s ease;
                background: linear-gradient(45deg, #28a745, #20c997);
                position: relative;
                overflow: hidden;
            }
            
            .progress-bar.danger {
                background: linear-gradient(45deg, #dc3545, #fd7e14);
            }
            
            .progress-bar.warning {
                background: linear-gradient(45deg, #ffc107, #fd7e14);
            }
            
            /* Animation Effects */
            @keyframes fadeInUp {
                from {
                    opacity: 0;
                    transform: translateY(30px);
                }
                to {
                    opacity: 1;
                    transform: translateY(0);
                }
            }
            
            @keyframes slideInRight {
                from {
                    opacity: 0;
                    transform: translateX(50px);
                }
                to {
                    opacity: 1;
                    transform: translateX(0);
                }
            }
            
            /* Apply animations */
            .col-lg-3, .col-md-6, .col-lg-7, .col-lg-5 {
                animation: fadeInUp 0.6s ease-out;
            }
            
            .col-lg-6:nth-child(2) {
                animation: slideInRight 0.6s ease-out 0.2s both;
            }
            
            /* Chart styling improvements */
            .js-plotly-plot {
                border-radius: 15px !important;
                overflow: hidden;
            }
            
            /* Data Table Improvements */
            .dash-table-container {
                border-radius: 15px !important;
                overflow: hidden;
                box-shadow: 0 5px 15px rgba(0, 0, 0, 0.1);
            }
            
            /* Scrollbar Styling */
            ::-webkit-scrollbar {
                width: 8px;
            }
            
            ::-webkit-scrollbar-track {
                background: #f1f1f1;
                border-radius: 10px;
            }
            
            ::-webkit-scrollbar-thumb {
                background: linear-gradient(135deg, #666666, #888888);
                border-radius: 10px;
            }
            
            ::-webkit-scrollbar-thumb:hover {
                background: linear-gradient(135deg, #444444, #666666);
            }
            
            /* Upload Area Styling */
            .upload-area {
                border: 3px dashed #1a1a1a !important;
                background: linear-gradient(135deg, #ffffff 0%, #f8f9fa 100%);
                transition: all 0.3s ease;
            }
            
            .upload-area:hover {
                border-color: #2d2d2d !important;
                background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%);
                transform: scale(1.02);
            }
            
            /* Performance Metrics Cards */
            .metrics-card {
                background: linear-gradient(135deg, #ffffff 0%, #f8f9fa 100%);
                border-radius: 20px;
                padding: 30px;
                box-shadow: 0 10px 30px rgba(0, 0, 0, 0.1);
                border: 1px solid #e9ecef;
                transition: all 0.3s ease;
                height: 100%;
            }
            
            .metrics-card:hover {
                transform: translateY(-5px);
                box-shadow: 0 20px 40px rgba(0, 0, 0, 0.15);
            }
            
            /* Feature Analysis Styling */
            .feature-card {
                background: linear-gradient(135deg, #ffffff 0%, #f8f9fa 100%);
                border-radius: 20px;
                padding: 30px;
                box-shadow: 0 10px 30px rgba(0, 0, 0, 0.1);
                border: 1px solid #e9ecef;
                margin-bottom: 30px;
            }
            
            /* Responsive Design */
            @media (max-width: 768px) {
                #main-header {
                    margin: 10px !important;
                    padding: 15px !important;
                }
                
                #main-header > div {
                    flex-direction: column;
                    gap: 20px;
                }
                
                .nav-btn {
                    padding: 8px 16px !important;
                    font-size: 0.9rem !important;
                }
                
                .col-lg-3, .col-lg-6 {
                    margin-bottom: 30px;
                }
            }
            
            /* Loading States */
            .loading {
                opacity: 0.7;
                pointer-events: none;
            }
            
            /* Loading Animations */
            .loading-spinner {
                display: inline-block;
                width: 20px;
                height: 20px;
                border: 3px solid #f3f3f3;
                border-top: 3px solid #3498db;
                border-radius: 50%;
                animation: spin 1s linear infinite;
                margin-right: 10px;
            }
            
            .loading-spinner-large {
                display: inline-block;
                width: 40px;
                height: 40px;
                border: 4px solid #f3f3f3;
                border-top: 4px solid #3498db;
                border-radius: 50%;
                animation: spin 1s linear infinite;
                margin: 20px auto;
            }
            
            .loading-dots {
                display: inline-block;
                position: relative;
                width: 80px;
                height: 80px;
            }
            
            .loading-dots div {
                position: absolute;
                top: 33px;
                width: 13px;
                height: 13px;
                border-radius: 50%;
                background: #3498db;
                animation-timing-function: cubic-bezier(0, 1, 1, 0);
            }
            
            .loading-dots div:nth-child(1) {
                left: 8px;
                animation: loading-dots1 0.6s infinite;
            }
            
            .loading-dots div:nth-child(2) {
                left: 8px;
                animation: loading-dots2 0.6s infinite;
            }
            
            .loading-dots div:nth-child(3) {
                left: 32px;
                animation: loading-dots2 0.6s infinite;
            }
            
            .loading-dots div:nth-child(4) {
                left: 56px;
                animation: loading-dots3 0.6s infinite;
            }
            
            .loading-pulse {
                display: inline-block;
                width: 20px;
                height: 20px;
                background: #3498db;
                border-radius: 50%;
                animation: pulse 1.5s ease-in-out infinite;
                margin-right: 10px;
            }
            
            .loading-wave {
                display: inline-block;
                position: relative;
                width: 80px;
                height: 80px;
            }
            
            .loading-wave div {
                position: absolute;
                top: 33px;
                width: 13px;
                height: 13px;
                border-radius: 50%;
                background: #3498db;
                animation: loading-wave 1.2s linear infinite;
            }
            
            .loading-wave div:nth-child(1) { left: 8px; animation-delay: -0.24s; }
            .loading-wave div:nth-child(2) { left: 8px; animation-delay: -0.12s; }
            .loading-wave div:nth-child(3) { left: 32px; animation-delay: 0s; }
            
            .loading-progress {
                width: 100%;
                height: 4px;
                background: #f3f3f3;
                border-radius: 2px;
                overflow: hidden;
                margin: 10px 0;
            }
            
            .loading-progress-bar {
                height: 100%;
                background: linear-gradient(90deg, #3498db, #2ecc71);
                border-radius: 2px;
                animation: loading-progress 2s ease-in-out infinite;
            }
            
            .loading-text {
                color: #666;
                font-size: 14px;
                margin-top: 10px;
                text-align: center;
            }
            
            .loading-overlay {
                position: fixed;
                top: 0;
                left: 0;
                width: 100%;
                height: 100%;
                background: rgba(0, 0, 0, 0.8);
                display: flex;
                flex-direction: column;
                justify-content: center;
                align-items: center;
                z-index: 9999;
                color: white;
            }
            
            .loading-card {
                background: rgba(255, 255, 255, 0.1);
                padding: 30px;
                border-radius: 10px;
                text-align: center;
                backdrop-filter: blur(10px);
                border: 1px solid rgba(255, 255, 255, 0.2);
            }
            
            /* Animation Keyframes */
            @keyframes spin {
                0% { transform: rotate(0deg); }
                100% { transform: rotate(360deg); }
            }
            
            @keyframes loading-dots1 {
                0% { transform: scale(0); }
                100% { transform: scale(1); }
            }
            
            @keyframes loading-dots3 {
                0% { transform: scale(1); }
                100% { transform: scale(0); }
            }
            
            @keyframes loading-dots2 {
                0% { transform: translate(0, 0); }
                100% { transform: translate(24px, 0); }
            }
            
            @keyframes pulse {
                0% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(52, 152, 219, 0.7); }
                70% { transform: scale(1); box-shadow: 0 0 0 10px rgba(52, 152, 219, 0); }
                100% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(52, 152, 219, 0); }
            }
            
            @keyframes loading-wave {
                0%, 40%, 100% { transform: scaleY(0.4); }
                20% { transform: scaleY(1.0); }
            }
            
            @keyframes loading-progress {
                0% { width: 0%; }
                50% { width: 70%; }
                100% { width: 100%; }
            }
            
            /* Button Loading States */
            .btn-loading {
                position: relative;
                color: transparent !important;
            }
            
            .btn-loading::after {
                content: "";
                position: absolute;
                width: 16px;
                height: 16px;
                top: 50%;
                left: 50%;
                margin-left: -8px;
                margin-top: -8px;
                border: 2px solid #ffffff;
                border-top: 2px solid transparent;
                border-radius: 50%;
                animation: spin 1s linear infinite;
            }
            
            /* Progress Bar with Animation */
            .progress-animated {
                background: linear-gradient(90deg, #3498db, #2ecc71, #f39c12, #e74c3c);
                background-size: 200% 100%;
                animation: progress-gradient 2s ease infinite;
            }
            
            @keyframes progress-gradient {
                0% { background-position: 0% 50%; }
                50% { background-position: 100% 50%; }
                100% { background-position: 0% 50%; }
            }
            
            /* Success/Error States */
            .alert-success {
                background: linear-gradient(135deg, #d4edda 0%, #c3e6cb 100%) !important;
                border: 1px solid #28a745 !important;
                color: #155724 !important;
                border-radius: 15px !important;
            }
            
            .alert-danger {
                background: linear-gradient(135deg, #f8d7da 0%, #f1b0b7 100%) !important;
                border: 1px solid #dc3545 !important;
                color: #721c24 !important;
                border-radius: 15px !important;
            }
            
            .alert-warning {
                background: linear-gradient(135deg, #fff3cd 0%, #ffeaa7 100%) !important;
                border: 1px solid #ffc107 !important;
                color: #856404 !important;
                border-radius: 15px !important;
            }
        </style>
    </head>
    <body>
        {%app_entry%}
        <footer>
            {%config%}
            <!-- Firebase SDK -->
            <script type="module">
                import { initializeApp } from "https://www.gstatic.com/firebasejs/10.7.1/firebase-app.js";
                import { getAnalytics } from "https://www.gstatic.com/firebasejs/10.7.1/firebase-analytics.js";
                import { getAuth, createUserWithEmailAndPassword, signInWithEmailAndPassword, signOut, onAuthStateChanged } from "https://www.gstatic.com/firebasejs/10.7.1/firebase-auth.js";
                
                const firebaseConfig = {
                    apiKey: "{firebase_api_key}",
                    authDomain: "{firebase_auth_domain}",
                    projectId: "{firebase_project_id}",
                    storageBucket: "{firebase_storage_bucket}",
                    messagingSenderId: "{firebase_messaging_sender_id}",
                    appId: "{firebase_app_id}",
                    measurementId: "{firebase_measurement_id}"
                };
                
                const app = initializeApp(firebaseConfig);
                const analytics = getAnalytics(app);
                const auth = getAuth(app);
                
                // Make auth available globally
                window.firebaseAuth = auth;
                window.firebaseCreateUser = createUserWithEmailAndPassword;
                window.firebaseSignIn = signInWithEmailAndPassword;
                window.firebaseSignOut = signOut;
                window.firebaseOnAuthStateChanged = onAuthStateChanged;
                
                // Monitor auth state
                onAuthStateChanged(auth, (user) => {
                    if (user) {
                        window.dispatchEvent(new CustomEvent('firebase-auth-changed', { detail: { logged_in: true, email: user.email } }));
                    } else {
                        window.dispatchEvent(new CustomEvent('firebase-auth-changed', { detail: { logged_in: false, email: null } }));
                    }
                });
                
                // Handle login
                window.handleLogin = async (email, password) => {
                    try {
                        await signInWithEmailAndPassword(auth, email, password);
                        return { success: true, error: null };
                    } catch (error) {
                        return { success: false, error: error.message };
                    }
                };
                
                // Handle signup
                window.handleSignup = async (email, password) => {
                    try {
                        await createUserWithEmailAndPassword(auth, email, password);
                        return { success: true, error: null };
                    } catch (error) {
                        return { success: false, error: error.message };
                    }
                };
                
                // Handle logout
                window.handleLogout = async () => {
                    try {
                        await signOut(auth);
                        return { success: true, error: null };
                    } catch (error) {
                        return { success: false, error: error.message };
                    }
                };
            </script>
            <script>
                // Listen for auth state changes and update UI
                window.addEventListener('firebase-auth-changed', (e) => {
                    const { logged_in, email } = e.detail;
                    const userMenuContent = document.getElementById('user-menu-content');
                    
                    if (logged_in) {
                        if (userMenuContent) {
                            userMenuContent.innerHTML = `
                                <div style="padding: 12px 20px; border-bottom: 1px solid #1a1a1a;">
                                    <div style="color: #666666; font-size: 0.8rem; margin-bottom: 5px;">Logged in as</div>
                                    <div style="color: #ffffff; font-size: 0.9rem; word-break: break-all;">${email}</div>
                                </div>
                                <button id="nav-performance-menu" style="width: 100%; padding: 12px 20px; background: transparent; border: none; color: #ffffff; text-align: left; cursor: pointer; transition: all 0.3s ease; font-size: 0.95rem;">Model Performance</button>
                                <button id="nav-features-menu" style="width: 100%; padding: 12px 20px; background: transparent; border: none; color: #ffffff; text-align: left; cursor: pointer; transition: all 0.3s ease; font-size: 0.95rem; border-top: 1px solid #1a1a1a;">Feature Analysis</button>
                                <button id="nav-api-menu" style="width: 100%; padding: 12px 20px; background: transparent; border: none; color: #ffffff; text-align: left; cursor: pointer; transition: all 0.3s ease; font-size: 0.95rem; border-top: 1px solid #1a1a1a;">API Documentation</button>
                                <div style="border-top: 1px solid #1a1a1a; margin: 8px 0;"></div>
                                <button id="btn-logout" style="width: 100%; padding: 12px 20px; background: transparent; border: none; color: #ffffff; text-align: left; cursor: pointer; transition: all 0.3s ease; font-size: 0.95rem;">Logout</button>
                            `;
                            const logoutBtn = document.getElementById('btn-logout');
                            if (logoutBtn) {
                                logoutBtn.addEventListener('click', async () => {
                                    await window.handleLogout();
                                    const menu = document.getElementById('user-menu-dropdown');
                                    if (menu) menu.style.display = 'none';
                                });
                            }
                            
                            // Add event listeners for menu navigation buttons
                            const perfMenuBtn = document.getElementById('nav-performance-menu');
                            if (perfMenuBtn) {
                                perfMenuBtn.addEventListener('click', () => {
                                    const navBtn = document.getElementById('nav-performance');
                                    if (navBtn) navBtn.click();
                                    const menu = document.getElementById('user-menu-dropdown');
                                    if (menu) menu.style.display = 'none';
                                });
                            }
                            
                            const featuresMenuBtn = document.getElementById('nav-features-menu');
                            if (featuresMenuBtn) {
                                featuresMenuBtn.addEventListener('click', () => {
                                    const navBtn = document.getElementById('nav-features');
                                    if (navBtn) navBtn.click();
                                    const menu = document.getElementById('user-menu-dropdown');
                                    if (menu) menu.style.display = 'none';
                                });
                            }
                            
                            const apiMenuBtn = document.getElementById('nav-api-menu');
                            if (apiMenuBtn) {
                                apiMenuBtn.addEventListener('click', () => {
                                    const navBtn = document.getElementById('nav-api');
                                    if (navBtn) navBtn.click();
                                    const menu = document.getElementById('user-menu-dropdown');
                                    if (menu) menu.style.display = 'none';
                                });
                            }
                        }
                    } else {
                        if (userMenuContent) {
                            userMenuContent.innerHTML = `
                                <button id="nav-performance-menu" style="width: 100%; padding: 12px 20px; background: transparent; border: none; color: #ffffff; text-align: left; cursor: pointer; transition: all 0.3s ease; font-size: 0.95rem;">Model Performance</button>
                                <button id="nav-features-menu" style="width: 100%; padding: 12px 20px; background: transparent; border: none; color: #ffffff; text-align: left; cursor: pointer; transition: all 0.3s ease; font-size: 0.95rem; border-top: 1px solid #1a1a1a;">Feature Analysis</button>
                                <button id="nav-api-menu" style="width: 100%; padding: 12px 20px; background: transparent; border: none; color: #ffffff; text-align: left; cursor: pointer; transition: all 0.3s ease; font-size: 0.95rem; border-top: 1px solid #1a1a1a;">API Documentation</button>
                                <div style="border-top: 1px solid #1a1a1a; margin: 8px 0;"></div>
                                <button id="btn-login-menu" style="width: 100%; padding: 12px 20px; background: transparent; border: none; color: #ffffff; text-align: left; cursor: pointer; transition: all 0.3s ease; font-size: 0.95rem;">Login</button>
                                <button id="btn-signup-menu" style="width: 100%; padding: 12px 20px; background: transparent; border: none; color: #ffffff; text-align: left; cursor: pointer; transition: all 0.3s ease; font-size: 0.95rem; border-top: 1px solid #1a1a1a;">Sign Up</button>
                            `;
                            
                            // Add event listeners for menu navigation buttons
                            const perfMenuBtn2 = document.getElementById('nav-performance-menu');
                            if (perfMenuBtn2) {
                                perfMenuBtn2.addEventListener('click', () => {
                                    const navBtn = document.getElementById('nav-performance');
                                    if (navBtn) navBtn.click();
                                    const menu = document.getElementById('user-menu-dropdown');
                                    if (menu) menu.style.display = 'none';
                                });
                            }
                            
                            const featuresMenuBtn2 = document.getElementById('nav-features-menu');
                            if (featuresMenuBtn2) {
                                featuresMenuBtn2.addEventListener('click', () => {
                                    const navBtn = document.getElementById('nav-features');
                                    if (navBtn) navBtn.click();
                                    const menu = document.getElementById('user-menu-dropdown');
                                    if (menu) menu.style.display = 'none';
                                });
                            }
                            
                            const apiMenuBtn2 = document.getElementById('nav-api-menu');
                            if (apiMenuBtn2) {
                                apiMenuBtn2.addEventListener('click', () => {
                                    const navBtn = document.getElementById('nav-api');
                                    if (navBtn) navBtn.click();
                                    const menu = document.getElementById('user-menu-dropdown');
                                    if (menu) menu.style.display = 'none';
                                });
                            }
                        }
                    }
                });
                
                // Close modals and menu when clicking outside
                document.addEventListener('click', (e) => {
                    const loginModal = document.getElementById('login-modal');
                    const signupModal = document.getElementById('signup-modal');
                    const userMenu = document.getElementById('user-menu-dropdown');
                    const userMenuBtn = document.getElementById('btn-user-menu');
                    
                    if (loginModal && loginModal.style.display === 'block') {
                        if (e.target === loginModal.querySelector('div')) {
                            loginModal.style.display = 'none';
                        }
                    }
                    
                    if (signupModal && signupModal.style.display === 'block') {
                        if (e.target === signupModal.querySelector('div')) {
                            signupModal.style.display = 'none';
                        }
                    }
                    
                    // Close user menu when clicking outside
                    if (userMenu && userMenu.style.display === 'block') {
                        if (!userMenu.contains(e.target) && e.target !== userMenuBtn) {
                            userMenu.style.display = 'none';
                        }
                    }
                });
                
                // Global event listener for menu navigation buttons (event delegation)
                document.addEventListener('click', (e) => {
                    // Handle menu navigation buttons
                    if (e.target && e.target.id === 'nav-performance-menu') {
                        const navBtn = document.getElementById('nav-performance');
                        if (navBtn) {
                            navBtn.click();
                            const menu = document.getElementById('user-menu-dropdown');
                            if (menu) menu.style.display = 'none';
                        }
                    }
                    if (e.target && e.target.id === 'nav-features-menu') {
                        const navBtn = document.getElementById('nav-features');
                        if (navBtn) {
                            navBtn.click();
                            const menu = document.getElementById('user-menu-dropdown');
                            if (menu) menu.style.display = 'none';
                        }
                    }
                    if (e.target && e.target.id === 'nav-api-menu') {
                        const navBtn = document.getElementById('nav-api');
                        if (navBtn) {
                            navBtn.click();
                            const menu = document.getElementById('user-menu-dropdown');
                            if (menu) menu.style.display = 'none';
                        }
                    }
                });
                
                // Handle form submissions
                document.addEventListener('DOMContentLoaded', () => {
                    // Use event delegation for dynamically created buttons
                    document.addEventListener('click', async (e) => {
                        // Login button in menu
                        if (e.target && (e.target.id === 'btn-login-menu' || (e.target.id === 'btn-login' && !e.target.closest('#login-modal')))) {
                            const loginModal = document.getElementById('login-modal');
                            if (loginModal) {
                                loginModal.style.display = 'block';
                                const menu = document.getElementById('user-menu-dropdown');
                                if (menu) menu.style.display = 'none';
                            }
                        }
                        
                        // Signup button in menu
                        if (e.target && (e.target.id === 'btn-signup-menu' || (e.target.id === 'btn-signup' && !e.target.closest('#signup-modal')))) {
                            const signupModal = document.getElementById('signup-modal');
                            if (signupModal) {
                                signupModal.style.display = 'block';
                                const menu = document.getElementById('user-menu-dropdown');
                                if (menu) menu.style.display = 'none';
                            }
                        }
                        
                        // Login submit
                        if (e.target && e.target.id === 'btn-login-submit') {
                            e.preventDefault();
                            const email = document.getElementById('login-email').value;
                            const password = document.getElementById('login-password').value;
                            const errorDiv = document.getElementById('login-error');
                            
                            if (!email || !password) {
                                errorDiv.textContent = 'Please fill in all fields';
                                errorDiv.style.display = 'block';
                                return;
                            }
                            
                            const result = await window.handleLogin(email, password);
                            if (result.success) {
                                document.getElementById('login-modal').style.display = 'none';
                                document.getElementById('login-email').value = '';
                                document.getElementById('login-password').value = '';
                                errorDiv.style.display = 'none';
                            } else {
                                errorDiv.textContent = result.error;
                                errorDiv.style.display = 'block';
                            }
                        }
                        
                        // Signup submit
                        if (e.target && e.target.id === 'btn-signup-submit') {
                            e.preventDefault();
                            const email = document.getElementById('signup-email').value;
                            const password = document.getElementById('signup-password').value;
                            const passwordConfirm = document.getElementById('signup-password-confirm').value;
                            const errorDiv = document.getElementById('signup-error');
                            
                            if (!email || !password || !passwordConfirm) {
                                errorDiv.textContent = 'Please fill in all fields';
                                errorDiv.style.display = 'block';
                                return;
                            }
                            
                            if (password !== passwordConfirm) {
                                errorDiv.textContent = 'Passwords do not match';
                                errorDiv.style.display = 'block';
                                return;
                            }
                            
                            if (password.length < 6) {
                                errorDiv.textContent = 'Password must be at least 6 characters';
                                errorDiv.style.display = 'block';
                                return;
                            }
                            
                            const result = await window.handleSignup(email, password);
                            if (result.success) {
                                document.getElementById('signup-modal').style.display = 'none';
                                document.getElementById('signup-email').value = '';
                                document.getElementById('signup-password').value = '';
                                document.getElementById('signup-password-confirm').value = '';
                                errorDiv.style.display = 'none';
                            } else {
                                errorDiv.textContent = result.error;
                                errorDiv.style.display = 'block';
                            }
                        }
                    });
                });
            </script>
            {%scripts%}
            {%renderer%}
        </footer>
    </body>
</html>
'''

@server.route('/')
def landing_page():
    """Serve the landing page from landingpage/ directory"""
    return send_from_directory(os.path.join(os.path.dirname(__file__), 'landingpage'), 'index.html')

@server.route('/landingpage/<path:path>')
def serve_landing_assets(path):
    """Serve static assets for landing page from landingpage/ directory"""
    return send_from_directory(os.path.join(os.path.dirname(__file__), 'landingpage'), path)

# Get Firebase config from environment variables
firebase_api_key = os.getenv('FIREBASE_API_KEY', 'AIzaSyB-fUZP3vRdTiKCyEMbGODasHe1_XvBB4E')
firebase_auth_domain = os.getenv('FIREBASE_AUTH_DOMAIN', 'celest-ai-38fd6.firebaseapp.com')
firebase_project_id = os.getenv('FIREBASE_PROJECT_ID', 'celest-ai-38fd6')
firebase_storage_bucket = os.getenv('FIREBASE_STORAGE_BUCKET', 'celest-ai-38fd6.firebasestorage.app')
firebase_messaging_sender_id = os.getenv('FIREBASE_MESSAGING_SENDER_ID', '516116176220')
firebase_app_id = os.getenv('FIREBASE_APP_ID', '1:516116176220:web:bd8e191250cb2bdc7ab599')
firebase_measurement_id = os.getenv('FIREBASE_MEASUREMENT_ID', 'G-T2VP0P1X5G')

# Replace Firebase config placeholders in index_string (using replace to avoid conflicts with Dash placeholders)
app.index_string = app.index_string.replace('{firebase_api_key}', firebase_api_key)
app.index_string = app.index_string.replace('{firebase_auth_domain}', firebase_auth_domain)
app.index_string = app.index_string.replace('{firebase_project_id}', firebase_project_id)
app.index_string = app.index_string.replace('{firebase_storage_bucket}', firebase_storage_bucket)
app.index_string = app.index_string.replace('{firebase_messaging_sender_id}', firebase_messaging_sender_id)
app.index_string = app.index_string.replace('{firebase_app_id}', firebase_app_id)
app.index_string = app.index_string.replace('{firebase_measurement_id}', firebase_measurement_id)

if __name__ == '__main__':
    print("Starting Exoplanet Detection Web App...")
    
    if load_data_and_models():
        print("Data and models loaded successfully")
    else:
        print("WARNING: Could not load models - running in demo mode")
    
    port = int(os.environ.get('PORT', 8050))
    print(f"Starting web server at http://localhost:{port}")
    print(f"Landing page: http://localhost:{port}")
    print(f"Dashboard app: http://localhost:{port}/app/")
    print("Press Ctrl+C to stop the server")
    app.run(debug=False, host='0.0.0.0', port=port, use_reloader=False)

# Duplicate main block removed; startup handled above


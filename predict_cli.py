"""
predict_cli.py

This is an interactive command-line interface (CLI) tool. It loads the trained
Linear Regression model and prompts the user to enter specifications for a house:
- Square Footage
- Number of Bedrooms
- Number of Bathrooms

It then calculates and displays the predicted market price.
"""

import sys
import os
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt, FloatPrompt, IntPrompt

# Import prediction functions
try:
    from src.prediction import load_model, predict_price
except ImportError:
    # If run outside the root workspace dir, ensure path is included
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from src.prediction import load_model, predict_price

console = Console()

def run_interactive_cli():
    console.print(Panel(
        "[bold cyan]Welcome to the House Price Predictor CLI[/bold cyan]\n"
        "[dim]Powered by Scikit-Learn Linear Regression[/dim]",
        title="Predictor Tool",
        expand=False
    ))
    
    # 1. Load trained model
    model_path = os.path.join('models', 'linear_regression_model.pkl')
    
    if not os.path.exists(model_path):
        console.print(f"[bold red]Error:[/bold red] Model file not found at '{model_path}'.")
        console.print("Please run [yellow]python main.py[/yellow] first to train and save the model.")
        sys.exit(1)
        
    try:
        model = load_model(model_path)
    except Exception as e:
        console.print(f"[bold red]Error loading model:[/bold red] {e}")
        sys.exit(1)
        
    console.print("[green][OK] Model loaded successfully![/green]\n")
    
    # 2. Get User Input with validation
    while True:
        try:
            console.print("[bold yellow]Please enter the house specifications below:[/bold yellow]")
            
            # Square footage validation (positive number)
            sqft = FloatPrompt.ask("Enter Square Footage (e.g., 500 - 10000)")
            if sqft <= 0:
                console.print("[red]Square footage must be a positive number. Please try again.[/red]")
                continue
                
            # Bedrooms validation (typical range 1-10)
            beds = IntPrompt.ask("Enter Number of Bedrooms (e.g., 1 - 10)")
            if beds <= 0:
                console.print("[red]Number of bedrooms must be at least 1. Please try again.[/red]")
                continue
                
            # Bathrooms validation (typical range 1-10, can be decimal)
            baths = FloatPrompt.ask("Enter Number of Bathrooms (e.g., 1 - 10)")
            if baths <= 0:
                console.print("[red]Number of bathrooms must be at least 1. Please try again.[/red]")
                continue
                
            # Make prediction
            console.print("\n[cyan]Calculating prediction...[/cyan]")
            price = predict_price(model, sqft, beds, baths)
            
            # Format and display output in a beautiful panel
            result_text = (
                f"[bold]House Specifications Entered:[/bold]\n"
                f"  - Square Footage : [cyan]{sqft:,.2f} sq ft[/cyan]\n"
                f"  - Bedrooms       : [cyan]{beds}[/cyan]\n"
                f"  - Bathrooms      : [cyan]{baths}[/cyan]\n\n"
                f"[bold green]Estimated Selling Price: ${price:,.2f}[/bold green]"
            )
            console.print(Panel(result_text, title="Prediction Result", border_style="green", expand=False))
            
        except ValueError:
            console.print("[red]Invalid input format. Please enter numbers only.[/red]")
            continue
        except Exception as e:
            console.print(f"[red]An unexpected error occurred: {e}[/red]")
            
        # Ask to continue
        choice = Prompt.ask("\nWould you like to predict another house price?", choices=["yes", "no"], default="yes")
        if choice.lower() != 'yes':
            break
            
    console.print("\n[bold cyan]Thank you for using the House Price Predictor CLI! Goodbye.[/bold cyan]")

if __name__ == "__main__":
    run_interactive_cli()

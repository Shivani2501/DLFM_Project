"""
Script to analyze evaluation results from eval_custom_tasks.py
"""

import pandas as pd
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

def load_results(results_file):
    """Load results from JSONL file."""
    df = pd.read_json(results_file, lines=True)
    # Filter out errors
    df = df[df['accuracy'].notna()].copy()
    return df

def print_summary(df):
    """Print summary statistics."""
    print("\n" + "="*70)
    print("EVALUATION SUMMARY")
    print("="*70)
    
    print(f"\nTotal evaluations: {len(df)}")
    print(f"Recipes evaluated: {df['recipe'].nunique()}")
    print(f"Sizes evaluated: {df['size'].nunique()}")
    print(f"Tasks evaluated: {df['task'].nunique()}")
    print(f"Average accuracy: {df['accuracy'].mean():.2%}")
    
    print("\n" + "-"*70)
    print("ACCURACY BY TASK")
    print("-"*70)
    task_stats = df.groupby('task').agg({
        'accuracy': ['mean', 'std', 'min', 'max']
    }).round(4)
    task_stats.columns = ['Mean', 'Std', 'Min', 'Max']
    print(task_stats.to_string())
    
    print("\n" + "-"*70)
    print("ACCURACY BY MODEL SIZE")
    print("-"*70)
    size_order = ['150M', '300M', '530M', '750M', '1B']
    size_stats = df.groupby('size').agg({
        'accuracy': ['mean', 'std', 'count']
    }).round(4)
    size_stats.columns = ['Mean', 'Std', 'Count']
    # Reorder by size
    size_stats = size_stats.reindex([s for s in size_order if s in size_stats.index])
    print(size_stats.to_string())
    
    print("\n" + "-"*70)
    print("TOP 10 RECIPES (by average accuracy)")
    print("-"*70)
    recipe_stats = df.groupby('recipe')['accuracy'].mean().sort_values(ascending=False).head(10)
    for i, (recipe, acc) in enumerate(recipe_stats.items(), 1):
        print(f"{i:2d}. {recipe:50s} {acc:.2%}")
    
    print("\n" + "-"*70)
    print("BOTTOM 10 RECIPES (by average accuracy)")
    print("-"*70)
    recipe_stats_bottom = df.groupby('recipe')['accuracy'].mean().sort_values(ascending=True).head(10)
    for i, (recipe, acc) in enumerate(recipe_stats_bottom.items(), 1):
        print(f"{i:2d}. {recipe:50s} {acc:.2%}")

def print_best_per_task(df):
    """Print best recipe for each task."""
    print("\n" + "="*70)
    print("BEST RECIPE PER TASK")
    print("="*70)
    
    for task in sorted(df['task'].unique()):
        task_df = df[df['task'] == task]
        best_recipes = task_df.groupby('recipe')['accuracy'].mean().sort_values(ascending=False).head(3)
        
        print(f"\n{task.upper()}")
        print("-" * 70)
        for i, (recipe, acc) in enumerate(best_recipes.items(), 1):
            # Get performance across sizes
            recipe_task_df = task_df[task_df['recipe'] == recipe]
            sizes_perf = recipe_task_df.groupby('size')['accuracy'].mean()
            size_str = ', '.join([f"{s}:{acc:.2%}" for s, acc in sizes_perf.items()])
            print(f"  {i}. {recipe:45s} {acc:.2%}")
            print(f"     By size: {size_str}")

def create_heatmap(df, output_dir):
    """Create heatmap of recipe × task performance."""
    print("\n" + "="*70)
    print("GENERATING HEATMAP")
    print("="*70)
    
    # Create pivot table
    pivot = df.groupby(['recipe', 'task'])['accuracy'].mean().reset_index()
    pivot_table = pivot.pivot(index='recipe', columns='task', values='accuracy')
    
    # Sort by average performance
    pivot_table['average'] = pivot_table.mean(axis=1)
    pivot_table = pivot_table.sort_values('average', ascending=False)
    pivot_table = pivot_table.drop('average', axis=1)
    
    # Create figure
    plt.figure(figsize=(12, 16))
    sns.heatmap(pivot_table, annot=True, fmt='.2%', cmap='RdYlGn', 
                center=pivot_table.values.mean(), cbar_kws={'label': 'Accuracy'})
    plt.title('Recipe Performance Across Tasks', fontsize=16, pad=20)
    plt.xlabel('Task', fontsize=12)
    plt.ylabel('Recipe', fontsize=12)
    plt.tight_layout()
    
    output_path = Path(output_dir) / 'heatmap.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Heatmap saved to: {output_path}")
    plt.close()

def create_scaling_plot(df, output_dir):
    """Create plot showing how accuracy scales with model size."""
    print("\n" + "="*70)
    print("GENERATING SCALING PLOTS")
    print("="*70)
    
    size_order = ['150M', '300M', '530M', '750M', '1B']
    size_params = {'150M': 151, '300M': 320, '530M': 530, '750M': 681, '1B': 1177}
    
    # Create a plot for each task
    tasks = sorted(df['task'].unique())
    n_tasks = len(tasks)
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    for idx, task in enumerate(tasks):
        ax = axes[idx]
        task_df = df[df['task'] == task]
        
        # Get top 5 recipes for this task
        top_recipes = task_df.groupby('recipe')['accuracy'].mean().sort_values(ascending=False).head(5).index
        
        for recipe in top_recipes:
            recipe_task_df = task_df[task_df['recipe'] == recipe]
            
            # Get performance at each size
            size_perf = []
            size_params_list = []
            for size in size_order:
                perf = recipe_task_df[recipe_task_df['size'] == size]['accuracy'].mean()
                if pd.notna(perf):
                    size_perf.append(perf * 100)
                    size_params_list.append(size_params[size])
            
            if size_perf:
                ax.plot(size_params_list, size_perf, marker='o', label=recipe[:30], linewidth=2)
        
        ax.set_xlabel('Model Size (M params)', fontsize=10)
        ax.set_ylabel('Accuracy (%)', fontsize=10)
        ax.set_title(task.upper(), fontsize=12)
        ax.legend(fontsize=8, loc='best')
        ax.grid(True, alpha=0.3)
        ax.set_xscale('log')
    
    # Hide extra subplots
    for idx in range(n_tasks, len(axes)):
        axes[idx].set_visible(False)
    
    plt.suptitle('Model Scaling: Top 5 Recipes per Task', fontsize=16, y=0.995)
    plt.tight_layout()
    
    output_path = Path(output_dir) / 'scaling_plots.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Scaling plots saved to: {output_path}")
    plt.close()

def export_latex_table(df, output_dir):
    """Export results as LaTeX table."""
    print("\n" + "="*70)
    print("GENERATING LATEX TABLE")
    print("="*70)
    
    # Create pivot table
    pivot = df.groupby(['recipe', 'task'])['accuracy'].mean().reset_index()
    pivot_table = pivot.pivot(index='recipe', columns='task', values='accuracy')
    
    # Add average column
    pivot_table['Average'] = pivot_table.mean(axis=1)
    
    # Sort by average
    pivot_table = pivot_table.sort_values('Average', ascending=False)
    
    # Format as percentages
    pivot_table_pct = (pivot_table * 100).round(2)
    
    # Export to LaTeX
    latex_str = pivot_table_pct.to_latex(float_format="%.2f")
    
    output_path = Path(output_dir) / 'results_table.tex'
    with open(output_path, 'w') as f:
        f.write(latex_str)
    
    print(f"✓ LaTeX table saved to: {output_path}")

def export_csv(df, output_dir):
    """Export summary statistics to CSV."""
    print("\n" + "="*70)
    print("GENERATING CSV SUMMARIES")
    print("="*70)
    
    output_dir = Path(output_dir)
    
    # Summary by recipe
    recipe_summary = df.groupby('recipe').agg({
        'accuracy': ['mean', 'std', 'count']
    }).round(4)
    recipe_summary.columns = ['mean_accuracy', 'std_accuracy', 'num_evaluations']
    recipe_summary = recipe_summary.sort_values('mean_accuracy', ascending=False)
    recipe_path = output_dir / 'summary_by_recipe.csv'
    recipe_summary.to_csv(recipe_path)
    print(f"✓ Recipe summary saved to: {recipe_path}")
    
    # Summary by task
    task_summary = df.groupby('task').agg({
        'accuracy': ['mean', 'std', 'count']
    }).round(4)
    task_summary.columns = ['mean_accuracy', 'std_accuracy', 'num_evaluations']
    task_path = output_dir / 'summary_by_task.csv'
    task_summary.to_csv(task_path)
    print(f"✓ Task summary saved to: {task_path}")
    
    # Pivot table
    pivot = df.groupby(['recipe', 'task'])['accuracy'].mean().reset_index()
    pivot_table = pivot.pivot(index='recipe', columns='task', values='accuracy')
    pivot_path = output_dir / 'pivot_recipe_task.csv'
    pivot_table.to_csv(pivot_path)
    print(f"✓ Pivot table saved to: {pivot_path}")

def main():
    parser = argparse.ArgumentParser(description='Analyze evaluation results')
    parser.add_argument('--results-file', type=str, required=True,
                      help='Path to results.jsonl file')
    parser.add_argument('--output-dir', type=str, default=None,
                      help='Output directory for visualizations (default: same as results)')
    parser.add_argument('--no-plots', action='store_true',
                      help='Skip generating plots')
    parser.add_argument('--export-latex', action='store_true',
                      help='Export LaTeX table')
    parser.add_argument('--export-csv', action='store_true',
                      help='Export CSV summaries')
    
    args = parser.parse_args()
    
    # Set output directory
    if args.output_dir is None:
        args.output_dir = Path(args.results_file).parent
    
    # Load results
    print(f"Loading results from: {args.results_file}")
    df = load_results(args.results_file)
    
    # Print summaries
    print_summary(df)
    print_best_per_task(df)
    
    # Generate visualizations
    if not args.no_plots:
        try:
            create_heatmap(df, args.output_dir)
            create_scaling_plot(df, args.output_dir)
        except Exception as e:
            print(f"Warning: Could not generate plots: {e}")
            print("Install matplotlib and seaborn to enable plots: pip install matplotlib seaborn")
    
    # Export formats
    if args.export_latex:
        export_latex_table(df, args.output_dir)
    
    if args.export_csv:
        export_csv(df, args.output_dir)
    
    print("\n" + "="*70)
    print("✓ ANALYSIS COMPLETE")
    print("="*70)

if __name__ == '__main__':
    main()
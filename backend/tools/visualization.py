import plotly.express as px
import plotly.graph_objects as go

def histogram(df, column):
    return px.histogram(
        df,
        x=column,
        nbins=40,
        title=f"{column} Distribution",
    )

def boxplot(df, column):
    return px.box(
        df,
        y=column,
        title=f"{column} Box Plot",
    )

def bar_chart(df, column):
    counts = df[column].value_counts().reset_index()
    counts.columns = [column, "Count"]
    return px.bar(
        counts,
        x=column,
        y="Count",
        title=column,
    )

def line_chart(df, x, y):
    return px.line(
        df,
        x=x,
        y=y,
        title=f"{y} vs {x}",
    )

def heatmap(corr):
    return px.imshow(
        corr,
        text_auto=True,
        aspect="auto",
        title="Correlation Heatmap",
    )
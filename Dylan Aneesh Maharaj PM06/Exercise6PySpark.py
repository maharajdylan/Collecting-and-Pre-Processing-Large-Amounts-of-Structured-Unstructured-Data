from pyspark.sql import SparkSession
from pyspark.sql.functions import sum

# --- Create Spark session ---
spark = SparkSession.builder.appName("SuperstoreAnalysis").getOrCreate()

# --- Load dataset ---
df = spark.read.csv("Sample - Superstore.csv", header=True, inferSchema=True)

# --- Total Sales by Region ---
region_sales = df.groupBy("Region").agg(sum("Sales").alias("Total_Sales"))
region_sales.show()

# --- Total Profit by Region ---
region_profit = df.groupBy("Region").agg(sum("Profit").alias("Total_Profit"))
region_profit.show()

# --- Top 5 Products by Sales ---
top_products = (
    df.groupBy("Product Name")
      .agg(sum("Sales").alias("Total_Sales"))
      .orderBy("Total_Sales", ascending=False)
      .limit(5)
)
top_products.show()

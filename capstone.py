import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df=sns.load_dataset('penguins')
print(df.dropna())
print(df.head(3))
print(df.tail(3))
print(df.describe())
print(df.info())
print(df.dtypes)

sns.countplot(data=df, x='sex', hue='species')
plt.title('Gender of Species')
plt.xlabel('Gender')
plt.ylabel('Species')
plt.show()

sns.barplot(data=df, x='island', y='sex', hue='island')
plt.title('Gender per Island')
plt.xlabel('Island')
plt.ylabel('Gender')
plt.show()

sns.boxplot(data=df, x='species', y='body_mass_g')
plt.title('Weight per species')
plt.xlabel('Species')
plt.ylabel('Weight')
plt.show()

sns.stripplot(data=df, x='species', y='flipper_length_mm', jitter=True)
plt.title('Flipper Length per species')
plt.xlabel('Species')
plt.ylabel('Flipper Length')
plt.show()

c=df.corr(numeric_only=True)
sns.heatmap(c, annot=True, cmap='icefire')
plt.title('Heatmap of Penguins')
plt.show()

sns.scatterplot(data=df, x='species', y='bill_length_mm', hue='species')
plt.title('Bil length per species')
plt.xlabel('Species')
plt.ylabel('Bill')
plt.show()

sns.histplot(data=df, x='species', y='body_mass_g', bins=30)
plt.title('Weight per species')
plt.xlabel('Species')
plt.ylabel('Weight')
plt.show()

sns.kdeplot(data=df, hue='species', x='body_mass_g')
plt.title('Weight per species')
plt.xlabel('Species')
plt.ylabel('Weight')
plt.grid(True)
plt.show()

sns.swarmplot(data=df, x='species', y='body_mass_g')
plt.title('Weight per species')
plt.xlabel('Species')
plt.ylabel('Weight')
plt.show()

sns.jointplot(data=df, x='flipper_length_mm', y='body_mass_g', kind='kde')
plt.title('Weight per species')
plt.xlabel('Species')
plt.ylabel('Weight')
plt.show()

sns.pairplot(df[['bill_length_mm', 'flipper_length_mm', 'body_mass_g']])
plt.show()

sns.pointplot(data=df, x='species', y='body_mass_g', hue='sex')
plt.title('Weight per species - According to gender')
plt.xlabel('Species')
plt.ylabel('Weight')
plt.show()

sns.lmplot(data=df, x='flipper_length_mm', y='body_mass_g', hue='sex')
plt.title('Weight per species')
plt.xlabel('Species')
plt.ylabel('Weight')
plt.show()

plt.plot(data=df, subplot=True, color='blue')
plt.title('Weight per species')
plt.xlabel('Species')
plt.ylabel('Weight')
plt.show()
import matplotlib.pyplot as plt

x = [1,3,5]

angel = [0.72,0.75,0.72]
rio = [0.43,0.64,0.68]

plt.plot(x, angel, marker='o', label='Maulida')
plt.plot(x, rio, marker='o', label='IIM')

plt.axhline(y=0.45, color='r', linestyle='--', label='Threshold')

plt.title("Enrollment Size vs Recognition Accuracy")
plt.xlabel("Jumlah Foto Enrollment")
plt.ylabel("Similarity")
plt.legend()

plt.show()
import numpy as np
import matplotlib.pyplot as plt

# Размеры вычислительной области
NX = 400
NY = 160

# Координаты узлов сетки
x, y = np.meshgrid(
    np.arange(NX),
    np.arange(NY)
)

print(x.shape)
print(y.shape)


# Параметры цилиндра
CX = 100
CY = NY // 2
R = 15

# Маска препятствия
obstacle = (x - CX)**2 + (y - CY)**2 <= R**2

print("Количество узлов внутри цилиндра:", obstacle.sum())


# Начальные условия
U0 = 0.06

rho = np.ones((NY, NX))
ux = np.full((NY, NX), U0)
uy = np.zeros((NY, NX))

# Внутри цилиндра скорость равна нулю
ux[obstacle] = 0
uy[obstacle] = 0

# Модуль скорости
speed = np.sqrt(ux**2 + uy**2)


fig, ax = plt.subplots(figsize=(12, 5))

# Скрываем область внутри цилиндра
masked_speed = np.ma.masked_where(obstacle, speed)

cmap = plt.get_cmap("viridis").copy()
cmap.set_bad("black")

im = ax.imshow(
    masked_speed,
    origin="lower",
    cmap=cmap,
    extent=[-0.5, NX - 0.5, -0.5, NY - 0.5],
    vmin=0,
    vmax=U0
)

fig.colorbar(im, ax=ax, label="Скорость")

ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_title("Начальное поле скорости")
ax.set_aspect("equal")

plt.tight_layout()
plt.show()
import matplotlib.pyplot as plt
import matplotlib.patches as patches

def draw_magnetic_core():
    # Khởi tạo hình vẽ
    fig, ax = plt.subplots(figsize=(6, 6))

    # Kích thước (đơn vị: mm)
    outer_w, outer_h = 100, 100
    inner_w, inner_h = 80, 80
    copper_w, copper_h = 50, 50
    gap_width = 2  # Vẽ minh họa lớn hơn thực tế để dễ nhìn

    # Tọa độ giới hạn
    # Tâm (0,0)
    # Thép ngoài: [-50, 50]
    # Thép trong: [-40, 40] -> Bề dày gông từ = 10mm

    # 1. Vẽ các phần của Khối Thép (Steel Core - Gray)
    # Vì có khe hở, ta vẽ từng đoạn ghép lại thay vì vẽ hình vuông to trừ nhỏ.

    # Cạnh Trái (Left Leg)
    # x: [-50, -40], y: [-50, 50]
    ax.add_patch(patches.Rectangle((-50, -50), 10, 100, color='gray', label='Thép (Steel)'))

    # Cạnh Trên (Top Yoke)
    # x: [-40, 50], y: [40, 50]
    ax.add_patch(patches.Rectangle((-40, 40), 90, 10, color='gray'))

    # Cạnh Dưới (Bottom Yoke)
    # x: [-40, 50], y: [-50, -40]
    ax.add_patch(patches.Rectangle((-40, -50), 90, 10, color='gray'))

    # Cạnh Phải (Right Leg) - CÓ KHE HỞ KHÍ
    # x: [40, 50]
    # Giả sử khe hở nằm giữa trục hoành (y=0)
    gap_half = gap_width / 2

    # Phần trên khe hở
    ax.add_patch(patches.Rectangle((40, gap_half), 10, 40 - gap_half, color='gray'))
    # Phần dưới khe hở
    ax.add_patch(patches.Rectangle((40, -40), 10, 40 - gap_half, color='gray'))

    # 2. Vẽ Khối Đồng (Copper - Orange)
    # x: [-25, 25], y: [-25, 25]
    ax.add_patch(patches.Rectangle((-25, -25), 50, 50, color='orange', alpha=0.8, label='Đồng (Copper)'))

    # 3. Chú thích
    ax.text(0, 0, 'Copper\n50x50', ha='center', va='center', color='white', fontweight='bold')
    ax.text(0, 35, 'Lỗ khí (Air Window)', ha='center', fontsize=8, color='blue')
    
    # Mũi tên chỉ khe hở
    ax.annotate('Khe hở (Gap)', xy=(50, 0), xytext=(70, 0),
                arrowprops=dict(facecolor='black', shrink=0.05))

    # Thiết lập trục tọa độ
    ax.set_xlim(-60, 90)
    ax.set_ylim(-60, 60)
    ax.set_aspect('equal')
    ax.set_title('Mô hình Vật lý: Mạch từ & Cuộn dây')
    ax.legend(loc='upper left')
    plt.grid(True, linestyle='--', alpha=0.5)
    
    # Hiển thị
    plt.show()

if __name__ == "__main__":
    draw_magnetic_core()
from ultralytics import YOLO

if __name__ == "__main__":
    best = YOLO(r"C:\Users\user\Desktop\cv_fire\runs\fire_y26n_e50\weights\best.pt")
    m = best.val(data=r"C:\Users\user\Desktop\cv_fire\data.yaml", split="test", workers=4,
                 project=r"C:\Users\user\Desktop\cv_fire\runs", name="test_eval_script", exist_ok=True)
    print("mAP50", m.box.map50, "mAP50-95", m.box.map)
    print("P", m.box.mp, "R", m.box.mr)
    print("per-class mAP50", m.box.ap50)  # [smoke, fire] 순서

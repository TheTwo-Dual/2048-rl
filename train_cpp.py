import os
import time
import numpy as np
import core

def load_weights(path):
    if os.path.exists(path):
        print(f"【发现历史模型】正在接续训练: {path}")
        data = np.load(path, allow_pickle=True)
        return [data[f"w{i}"].tolist() for i in range(12)]
    else:
        print("【未找到模型】开启全新的从零训练...")
        return core.get_empty_network()

def save_weights(weights, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data = {f"w{i}": np.array(weights[i], dtype=np.float32) for i in range(12)}
    np.savez_compressed(path, **data)
    print(f"--> 模型已保存: {path}")

def main():
    print("=========================================")
    print("🚀 C++ OpenMP 极速训练启动！")
    print("=========================================")
    
    os.makedirs("models", exist_ok=True)
    weights = load_weights("models/latest.npz")
    
    alpha = 0.001
    total_episodes = 0
    scores_history = []
    start_time = time.time()
    
    NUM_THREADS = 4  
    
    try:
        while True:
            eps_per_thread = 50
            weights, scores = core.train_parallel(weights, eps_per_thread, alpha, 0.05, 0.25, NUM_THREADS)
            scores_history.extend(scores)
            total_episodes += eps_per_thread * NUM_THREADS
            
            if total_episodes % 1000 == 0:
                avg = np.mean(scores_history[-2000:])
                elapsed = time.time() - start_time
                eps = total_episodes / elapsed
                print(f"局数: {total_episodes:7d} | 均分: {avg:8.1f} | 速度: {eps:6.1f} 局/秒 | 用时: {elapsed/60:.1f} 分")
                
            if total_episodes % 20000 == 0:
                save_weights(weights, "models/latest.npz")
                
    except KeyboardInterrupt:
        print("\n收到中断信号，保存当前进度...")
        save_weights(weights, "models/latest.npz")

if __name__ == "__main__":
    main()
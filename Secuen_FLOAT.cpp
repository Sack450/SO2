#include <iostream>
#include <vector>
#include <chrono>
const int N = 4096;
std::vector<float> A(N * N);
std::vector<float> B(N * N);
std::vector<float> C(N * N);
int main() {
    std::cout << "Modo Secuencial (Sin OpenMP) con N = " << N << " [Tipo de dato: FLOAT]\n";
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            A[i * N + j] = i * 1.0f; 
            B[i * N + j] = (i == j) ? 1.0f : 0.0f;
            C[i * N + j] = 0.0f;
        }
    }
    auto start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < N; ++k) {
                sum += A[i * N + k] * B[k * N + j];
            }
            C[i * N + j] = sum;
        }
    }
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> t_msec = end - start;
    std::cout << "-------------------------------------------\n";
    std::cout << "Tiempo de ejecución (Secuencial): " << t_msec.count() << " ms\n";
    std::cout << "-------------------------------------------\n";
    return 0;
}
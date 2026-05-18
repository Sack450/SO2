#include <iostream>
#include <vector>
#include <chrono>
const int N = 4096;
std::vector<long> A(N * N);
std::vector<long> B(N * N);
std::vector<long> C(N * N);
int main() {
    std::cout << "Modo Secuencial (Sin OpenMP) con N = " << N << " [Tipo de dato: LONG]\n";
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            A[i * N + j] = (long)i;           
            B[i * N + j] = (i == j) ? 1 : 0;  
            C[i * N + j] = 0;                 
        }
    }
    auto start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            long sum = 0;
            for (int k = 0; k < N; ++k) {
                sum += A[i * N + k] * B[k * N + j];
            }
            C[i * N + j] = sum;
        }
    }
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> t_msec = end - start;
    std::cout << "-------------------------------------------\n";
    std::cout << "Tiempo de ejecución (Secuencial - LONG): " << t_msec.count() << " ms\n";
    std::cout << "-------------------------------------------\n";
    return 0;
}
#include <sycl/sycl.hpp>
#include <iostream>
#include <vector>
#include <chrono>

using namespace sycl;

// (256, 512, 1024, 2048, 4096, 8192)
const int N = 256;

// No usar mas de 16 (tamaño de la submatriz)
const int TILE_SIZE = 16;

int main() {
    queue q{ sycl::gpu_selector_v }; 
    
    auto device = q.get_device();
    
    std::cout << "Usando dispositivo: "
              << device.get_info<info::device::name>()
              << "\n";
              
    std::cout << "Unidades de Computo (Cores): " 
              << device.get_info<info::device::max_compute_units>() 
              << "\n";
    
    std::cout << "Calculando para N = " << N << " con TILE_SIZE = " << TILE_SIZE << "\n"; 

    // --- CÁLCULO DE MEMORIA TEÓRICA ---
    // Calculamos cuántos bytes ocupan las 3 matrices (A, B y C)
    // Usamos size_t para evitar desbordamiento con números grandes
    size_t num_elementos = (size_t)N * N;
    size_t bytes_por_matriz = num_elementos * sizeof(float);
    size_t total_bytes = bytes_por_matriz * 3; // A + B + C
    double total_mb = total_bytes / (1024.0 * 1024.0);
    // ----------------------------------

    std::vector<float> A(num_elementos);
    std::vector<float> B(num_elementos);
    std::vector<float> C(num_elementos);

    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            A[i * N + j] = i * 1.0f; 
            B[i * N + j] = (i == j) ? 1.0f : 0.0f;
        }
    }

    {
        buffer<float, 1> bufA(A.data(), range<1>(num_elementos));
        buffer<float, 1> bufB(B.data(), range<1>(num_elementos));
        buffer<float, 1> bufC(C.data(), range<1>(num_elementos));

        auto start = std::chrono::high_resolution_clock::now();

        q.submit([&](handler& h) {
            auto accA = bufA.get_access<access::mode::read>(h);
            auto accB = bufB.get_access<access::mode::read>(h);
            auto accC = bufC.get_access<access::mode::write>(h);

            sycl::local_accessor<float, 2> A_local(range<2>(TILE_SIZE, TILE_SIZE), h);
            sycl::local_accessor<float, 2> B_local(range<2>(TILE_SIZE, TILE_SIZE), h);

            range<2> global_range(N, N);
            range<2> local_range(TILE_SIZE, TILE_SIZE);
            nd_range<2> execution_range(global_range, local_range);

            h.parallel_for(execution_range, [=](nd_item<2> item) {
                int i = item.get_global_id(0);
                int j = item.get_global_id(1);
                int local_i = item.get_local_id(0);
                int local_j = item.get_local_id(1);

                float sum = 0.0f; 

                for (int k_block = 0; k_block < N; k_block += TILE_SIZE) {
                    A_local[local_i][local_j] = accA[i * N + (k_block + local_j)];
                    B_local[local_i][local_j] = accB[(k_block + local_i) * N + j];
                    
                    item.barrier(access::fence_space::local_space);

                    for (int k = 0; k < TILE_SIZE; ++k) {
                        sum += A_local[local_i][k] * B_local[k][local_j];
                    }
        
                    item.barrier(access::fence_space::local_space);
                }
                accC[i * N + j] = sum;
            });
        });
        
        q.wait();

        auto end = std::chrono::high_resolution_clock::now();

        std::chrono::duration<double, std::milli> t_msec = end - start;
        
        std::cout << "-------------------------------------------\n";
        std::cout << "Tiempo de ejecución (GPU - Tiled): " << t_msec.count() << " ms\n";
        // Imprimimos el cálculo de memoria realizado al inicio
        std::cout << "Memoria VRAM utilizada : " << total_mb << " MB\n";
        std::cout << "-------------------------------------------\n";
    }

    return 0;
}
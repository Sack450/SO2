#include <sycl/sycl.hpp>
#include <iostream>
#include <vector>
#include <chrono>

using namespace sycl;

// (256, 512, 1024, 2048, 4096, 8192)
const int N = 4096;


// No usar mas de 16 (tamaño de la submatriz)
const int TILE_SIZE = 16;


int main() {
    queue q{ sycl::gpu_selector_v }; 
    
    // Guardamos el dispositivo en una variable para poder consultarlo
    auto device = q.get_device();
    
    std::cout << "Usando dispositivo: "
              << device.get_info<info::device::name>()
              << "\n";
              
    std::cout << "Unidades de Computo (Cores): " 
              << device.get_info<info::device::max_compute_units>() 
              << "\n";
    
    std::cout << "Calculando para N = " << N << " con TILE_SIZE = " << TILE_SIZE << "\n"; 

    std::vector<float> A(N * N);
    std::vector<float> B(N * N);
    std::vector<float> C(N * N);

    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            A[i * N + j] = i * 1.0f; 
            B[i * N + j] = (i == j) ? 1.0f : 0.0f;
            // cada hilo calculará su suma total
        }
    }

    {
        buffer<float, 1> bufA(A.data(), range<1>(N * N));
        buffer<float, 1> bufB(B.data(), range<1>(N * N));
        buffer<float, 1> bufC(C.data(), range<1>(N * N));

        auto start = std::chrono::high_resolution_clock::now();

        q.submit([&](handler& h) {
            auto accA = bufA.get_access<access::mode::read>(h);
            auto accB = bufB.get_access<access::mode::read>(h);
            auto accC = bufC.get_access<access::mode::write>(h);

            
            // Un bloque para A y otro para B
            sycl::local_accessor<float, 2> A_local(range<2>(TILE_SIZE, TILE_SIZE), h);
            sycl::local_accessor<float, 2> B_local(range<2>(TILE_SIZE, TILE_SIZE), h);

            // 2. Definir el rango de ejecución (Global y Local)
            range<2> global_range(N, N);
            range<2> local_range(TILE_SIZE, TILE_SIZE);
            nd_range<2> execution_range(global_range, local_range);

            // 3. Lanzar el kernel usando nd_range (no un simple parallel_for)
            h.parallel_for(execution_range, [=](nd_item<2> item) {
                
                // Obtener coordenadas globales (para saber qué C[i][j] calcular)
                int i = item.get_global_id(0);
                int j = item.get_global_id(1);
                
                // Obtener coordenadas locales (para saber qué cargar en memoria local)
                int local_i = item.get_local_id(0);
                int local_j = item.get_local_id(1);

                float sum = 0.0f; // Acumulador local para C[i][j]

                // Iterar sobre los bloques en la dimensión 'k'
                for (int k_block = 0; k_block < N; k_block += TILE_SIZE) {
                    
                    // Cada hilo del work-group carga un elemento de A y B
                    A_local[local_i][local_j] = accA[i * N + (k_block + local_j)];
                    B_local[local_i][local_j] = accB[(k_block + local_i) * N + j];
                    
                
                    item.barrier(access::fence_space::local_space);

                    // Cada hilo calcula su suma parcial
                    for (int k = 0; k < TILE_SIZE; ++k) {
                        sum += A_local[local_i][k] * B_local[k][local_j];
                    }

        
                    // antes de cargar el siguiente bloque (sobrescribir A_local/B_local).
                    item.barrier(access::fence_space::local_space);
                }

                //  Escribir el resultado final en Memoria Global
                accC[i * N + j] = sum;
            });
        });
        
        q.wait();

        auto end = std::chrono::high_resolution_clock::now();

        std::chrono::duration<double, std::milli> t_msec = end - start;
        std::cout << "-------------------------------------------\n";
        std::cout << "Tiempo de ejecución (GPU - Tiled): " << t_msec.count() << " ms\n";
        std::cout << "-------------------------------------------\n";
    }

    return 0;
}
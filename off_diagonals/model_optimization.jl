@model function rahmstorf_posterior(sMatrix_1, sMatrix_2, levels)
    alpha ~ Normal(2.5, 0.4)
    t_eq ~ Normal(-0.9, 0.3)
    rho0 ~ truncated(Normal(.7, .2), -0.9999, 0.9999)
    sigma ~ truncated(Normal(8, 3), 0, 15)
    s0 ~ Normal(-90, 8)
    
    sea_levels_1 = MVector{length(sMatrix_1[:,3]), typeof(s0)}(sMatrix_1[:,3])
    sea_levels_2 = MVector{length(sMatrix_1[:,3]), typeof(s0)}(sMatrix_2[:,3])
    sea_levels_1[1] = s0
    sea_levels_2[1] = s0
    n = length(sea_levels_1)

    for t in 1:(n-1)
        sea_levels_1[t+1] = sea_levels_1[t] + alpha*(sMatrix_1[:,2][t] - t_eq)
        sea_levels_2[t+1] = sea_levels_2[t] + alpha*(sMatrix_2[:,2][t] - t_eq)
    end

    sea_levels = vcat(sea_levels_1, sea_levels_2)
    

    part1 = ((sqrt((sigma^2)*(1 - rho0^2)))/(1 - rho0^2))
    part2 = (rho0 .^ abs.(collect(1:n)' .- collect(1:n)))
    cov_matrix_1 = (part1 * part2) + Diagonal((sMatrix_1[:,4]).^2)
    cov_matrix_2 = (part1 * part2) + Diagonal((sMatrix_2[:,4]).^2)

    
    off_diag_matrix = zeros(n, n)


    cov_matrix = vcat(hcat(cov_matrix_1, off_diag_matrix), hcat(off_diag_matrix, cov_matrix_2))
    cov_matrix = Symmetric(cov_matrix)
    cov_matrix += Matrix(0.00001*I, size(cov_matrix))
    cov_matrix = (1/2)*(cov_matrix + transpose(cov_matrix))
    
    levels ~ MvNormal(sea_levels, cov_matrix)
end
function project_ga()
    clc; clear; close all;
    %%  Ρυθμίσεις Προβλήματος & Όρια
    u1_range = [-1, 2];
    u2_range = [-2, 1];
    
    n_gauss = 15;        % Αριθμός Γκαουσιανών
    n_params = 5;        % Παράμετροι: w, c1, c2, s1, s2
    n_genes = n_gauss * n_params;
    
    % Παράμετροι Γενετικού Αλγορίθμου
    pop_size = 300;       
    max_gen = 500;        
    elitism = 5;          
    
    % Όρια 
    % w: [-5, 5]
    % c: εντός των ορίων u1, u2
    % s: [0.12, 1.5] για να αποφυγω αποτομες μυτες
    lb_gene = [-5, u1_range(1), u2_range(1), 0.12, 0.12];
    ub_gene = [ 5, u1_range(2), u2_range(2), 1.50, 1.50];
    
    LB = repmat(lb_gene, 1, n_gauss);
    UB = repmat(ub_gene, 1, n_gauss);

    %%  Παραγωγή Δεδομένων (Training vs Validation)
    
    % Σύνολο Εκπαίδευσης 
    N_train = 800; 
    X_train = [ (u1_range(2)-u1_range(1))*rand(N_train,1)+u1_range(1), ...
                (u2_range(2)-u2_range(1))*rand(N_train,1)+u2_range(1) ];
    Y_train = target_func(X_train(:,1), X_train(:,2));

    % Σύνολο Αξιολόγησης 
    N_val = 400;
    X_val = [ (u1_range(2)-u1_range(1))*rand(N_val,1)+u1_range(1), ...
              (u2_range(2)-u2_range(1))*rand(N_val,1)+u2_range(1) ];
    Y_val = target_func(X_val(:,1), X_val(:,2));

    %% Αρχικοποίηση Πληθυσμού
    pop = zeros(pop_size, n_genes);
    for i = 1:pop_size
        pop(i,:) = LB + (UB - LB) .* rand(1, n_genes);
    end
    
    history_train = zeros(max_gen, 1);
    
    fprintf('Εκτέλεση Γενετικού Αλγορίθμου (Παρακαλώ περιμένετε)...\n');

    %%  Κύριος Βρόχος 
    for gen = 1:max_gen
        
        %  Υπολογισμός Fitness 
        mse = zeros(pop_size, 1);
        for i = 1:pop_size
            Y_est = model_eval(pop(i,:), X_train(:,1), X_train(:,2), n_gauss);
            mse(i) = mean((Y_train - Y_est).^2);
        end
        
        % Ταξινόμηση
        [sorted_mse, idx] = sort(mse);
        pop = pop(idx, :);
        current_best_mse = sorted_mse(1);
        
        % Hybrid Local Search 
        if gen > 20 
            best_ind = pop(1,:);
            % Το βήμα μειώνεται σταδιακά για ακρίβεια
            step_scale = 0.1 * exp(-5 * gen/max_gen);
            
            for k = 1:n_genes
                orig_val = best_ind(k);
                range_k = UB(k) - LB(k);
                
                % Δοκιμαστική αλλαγή 
                attempt = max(LB(k), min(UB(k), orig_val + range_k * step_scale * (randi(2)*2-3))); 
                best_ind(k) = attempt;
                
                y_new = model_eval(best_ind, X_train(:,1), X_train(:,2), n_gauss);
                err_new = mean((Y_train - y_new).^2);
                
                if err_new < current_best_mse
                    current_best_mse = err_new;
                    pop(1, :) = best_ind; 
                else
                    best_ind(k) = orig_val; % Επαναφορά αν δεν βελτιώθηκε
                end
            end
        end
        
        history_train(gen) = current_best_mse;

        % Εμφάνιση προόδου ανά 50 γενιές
        if mod(gen, 50) == 0 || gen == 1
            fprintf('Gen: %4d | Train MSE: %.6f\n', gen, current_best_mse);
        end

        % Δημιουργία Νέας Γενιάς 
        new_pop = zeros(size(pop));
        new_pop(1:elitism, :) = pop(1:elitism, :); % Elitism
        
        num_parents = pop_size - elitism;
        parents_idx = zeros(num_parents, 1);
        
        % Επιλογή 
        for i = 1:num_parents
            cand = randi(pop_size, 3, 1); 
            [~, best_cand] = min(mse(cand));
            parents_idx(i) = cand(best_cand);
        end
        
        % Διασταύρωση & Μετάλλαξη 
        for i = 1:2:num_parents-1
            p1 = pop(parents_idx(i), :);
            p2 = pop(parents_idx(i+1), :);
            
            % Arithmetic Crossover
            alpha = rand(1, n_genes);
            c1 = alpha .* p1 + (1-alpha) .* p2;
            c2 = (1-alpha) .* p1 + alpha .* p2;
            
            % Adaptive Mutation
            mut_rate = 0.15 * (1 - gen/max_gen) + 0.01;
            
            if rand < 0.8
                mask = rand(1, n_genes) < mut_rate;
                noise = randn(1, n_genes) .* (UB-LB) * 0.05;
                c1(mask) = c1(mask) + noise(mask);
            end
            
            if rand < 0.8
                mask = rand(1, n_genes) < mut_rate;
                noise = randn(1, n_genes) .* (UB-LB) * 0.05;
                c2(mask) = c2(mask) + noise(mask);
            end
            
            % Έλεγχος ορίων 
            c1 = max(LB, min(UB, c1));
            c2 = max(LB, min(UB, c2));
            
            new_pop(elitism+i, :) = c1;
            new_pop(elitism+i+1, :) = c2;
        end
        pop = new_pop;
    end
    
    %% Αποτελέσματα & Εμφάνιση Πίνακα
    best_sol = pop(1,:);
    
    % Υπολογισμός τελικών σφαλμάτων
    Y_train_pred = model_eval(best_sol, X_train(:,1), X_train(:,2), n_gauss);
    final_train_mse = mean((Y_train - Y_train_pred).^2);
    
    Y_val_pred = model_eval(best_sol, X_val(:,1), X_val(:,2), n_gauss);
    final_val_mse = mean((Y_val - Y_val_pred).^2);
    
    fprintf('\n=================================================\n');
    fprintf('          ΤΕΛΙΚΑ ΑΠΟΤΕΛΕΣΜΑΤΑ (RESULTS)          \n');
    fprintf('=================================================\n');
    fprintf('Training MSE:   %.6f\n', final_train_mse);
    fprintf('Validation MSE: %.6f\n', final_val_mse);
    fprintf('-------------------------------------------------\n');

    fprintf('Παράμετροι των %d Γκαουσιανών :\n', n_gauss);
    fprintf('%4s | %10s | %10s | %10s | %10s | %10s\n', 'i', 'w', 'c1', 'c2', 'sigma1', 'sigma2');
    fprintf('-----|------------|------------|------------|------------|------------\n');
    
    for k = 1:n_gauss
        idx = (k-1)*5 + 1;
        w  = best_sol(idx);
        c1 = best_sol(idx+1);
        c2 = best_sol(idx+2);
        s1 = best_sol(idx+3);
        s2 = best_sol(idx+4);
        
        fprintf('%4d | %10.4f | %10.4f | %10.4f | %10.4f | %10.4f\n', k, w, c1, c2, s1, s2);
    end
    fprintf('=================================================\n');

    %% Γραφικές Παραστάσεις 
    % Δημιουργία πλέγματος
    n_grid = 80; 
    u1_plot = linspace(u1_range(1), u1_range(2), n_grid);
    u2_plot = linspace(u2_range(1), u2_range(2), n_grid);
    [U1, U2] = meshgrid(u1_plot, u2_plot);
    
    Z_true = target_func(U1, U2);
    Z_est_vec = model_eval(best_sol, U1(:), U2(:), n_gauss);
    Z_est = reshape(Z_est_vec, size(U1));
    
    % Κυρίως Σχήμα 
    figure('Position', [50, 50, 1300, 600], 'Color', 'w', 'Name', 'Final Comparison');
    
    subplot(1, 2, 1);
    surf(U1, U2, Z_true);
    title('Πραγματική Συνάρτηση (Real)', 'FontSize', 12, 'FontWeight', 'bold');
    xlabel('u_1'); ylabel('u_2'); zlabel('y');
    shading interp; colormap jet; grid on; box on; axis tight;
    view(-35, 30);
    
    subplot(1, 2, 2);
    surf(U1, U2, Z_est);
    title({'Εκτίμηση Μοντέλου (GA)', ...
           sprintf('Train MSE: %.5f | Val MSE: %.5f', final_train_mse, final_val_mse)}, ...
           'FontSize', 12, 'FontWeight', 'bold');
    xlabel('u_1'); ylabel('u_2'); zlabel('y');
    shading interp; colormap jet; grid on; box on; axis tight;
    view(-35, 30);
    
    % Διάγραμμα Σύγκλισης 
    figure('Position', [1000, 100, 400, 300], 'Color', 'w', 'Name', 'Convergence');
    semilogy(history_train, 'LineWidth', 2, 'Color', 'r');
    title('Καμπύλη Εκμάθησης (Train MSE)'); 
    xlabel('Γενιά'); ylabel('MSE'); grid on;

end

%% Βοηθητικές Συναρτήσεις

function y = target_func(u1, u2)
    y = sin(u1 + u2) .* sin(u2.^2);
end

function y = model_eval(genes, u1, u2, n_g)
    % Υπολογισμός εξόδου μοντέλου (Άθροισμα Γκαουσιανών)
    y = zeros(size(u1));
    for k = 1:n_g
        idx = (k-1)*5 + 1;
        w  = genes(idx);
        c1 = genes(idx+1);
        c2 = genes(idx+2);
        s1 = genes(idx+3);
        s2 = genes(idx+4);
        
        val = exp( - ( ((u1-c1).^2)./(2*s1^2) + ((u2-c2).^2)./(2*s2^2) ) );
        y = y + w * val;
    end
end
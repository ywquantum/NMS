//#include <iostream>
//#include <fstream>
//#include <sstream>
//#include <iomanip>
//#include <vector>
//#include <cmath>
//#include <stdexcept>
//#include <Eigen/Dense>
//#include <OsqpEigen/OsqpEigen.h>
//#include <algorithm>
//#include <limits>
//using namespace std;
//using namespace Eigen;
//
//// Define constants
//#define N_POINTS 4          // Number of points
//#define N_P 13              // Dimension of P
//#define N_U 5               // Dimension of U
//#define N_F 16           // Dimension of F
//
//
//// Regularization coefficient (applied to P)
//#define L1_REG 0.005      
//#define L2_REG 0.0001     
//
//class DeformationOptimizer {
//private:
//    MatrixXd Lambda;
//    MatrixXd C;
//    MatrixXd points;
//    VectorXd delta_x, delta_y;
//    // Rigid-body motion parameters
//    double rigid_X = 0.0;
//    double rigid_Y = 0.0;
//    double rigid_Theta = 0.0;
//    // Target vector D  
//    MatrixXd D;
//
//    // Results
//    VectorXd P;
//    VectorXd F;
//    double omega = 0.0;
//    MatrixXd U;
//    VectorXd dx_pred, dy_pred;
//
//    // Force bounds
//    double F_min;
//    double F_max;
//
//public:
//    DeformationOptimizer(const MatrixXd& C_,
//        const MatrixXd& Lambda_,
//        const MatrixXd& points_,
//        const VectorXd& delta_x_,
//        const VectorXd& delta_y_,
//        double Fmin = 0.0,
//        double Fmax = 130.0)
//        : C(C_), Lambda(Lambda_), points(points_),
//        delta_x(delta_x_), delta_y(delta_y_),
//        F_min(Fmin), F_max(Fmax) {
//
//        if (C.rows() != N_U || C.cols() != N_P)
//            throw runtime_error("C size must be 5 x 13.");
//        if (Lambda.rows() != N_F || Lambda.cols() != N_P)
//            throw runtime_error("Lambda size must be 16 x 13.");
//        if (points.rows() != N_POINTS || points.cols() != 2 ||
//            delta_x.size() != N_POINTS || delta_y.size() != N_POINTS)
//            throw runtime_error("points must be 4x2, delta_x/delta_y must be 4x1.");
//
//        dx_pred = VectorXd::Zero(N_POINTS);
//        dy_pred = VectorXd::Zero(N_POINTS);
//
//        P = VectorXd::Zero(N_P);
//        U = MatrixXd::Zero(1, N_U);
//        F = VectorXd::Zero(N_F);
//        D = MatrixXd::Zero(1, N_U);
//    }
//    static MatrixXd readCSV(const string& filename) {
//        ifstream file(filename);
//        if (!file.is_open()) throw runtime_error("Failed to open file: " + filename);
//        vector<vector<double>> data;
//        string line;
//        while (getline(file, line)) {
//            stringstream ss(line);
//            vector<double> row;
//            string cell;
//            while (getline(ss, cell, ',')) {
//                try { row.push_back(stod(cell)); }
//                catch (...) { throw runtime_error("CSV contains invalid numeric value"); }
//            }
//            if (!row.empty()) data.push_back(row);
//        }
//        if (data.empty()) throw runtime_error("CSV is empty: " + filename);
//
//        int rows = (int)data.size(), cols = (int)data[0].size();
//        MatrixXd mat(rows, cols);
//        for (int i = 0; i < rows; ++i) {
//            if ((int)data[i].size() != cols) throw runtime_error("CSV row length inconsistent: " + filename);
//            for (int j = 0; j < cols; ++j) mat(i, j) = data[i][j];
//        }
//        return mat;
//    }
//
//    // Compute D 
//    void fitDeformation() {
//        double a = points(0, 0) - points(1, 0);
//        double b = points(0, 1) - points(2, 1);
//
//        double dx1 = delta_x(0), dy1 = delta_y(0);
//        double dx2 = delta_x(1), dy2 = delta_y(1);
//        double dx3 = delta_x(2), dy3 = delta_y(2);
//        double dx4 = delta_x(3), dy4 = delta_y(3);
//
//        // Apply rigid-body translation and small-angle rotation
//        double X = (dx1 + dx2 + dx3 + dx4) / 4.0;
//        double Y = (dy1 + dy2 + dy3 + dy4) / 4.0;
//        double Theta = (a * (dx1 - dx2 - dx3 + dx4)
//            + b * (-dy1 - dy2 + dy3 + dy4))
//            / (2.0 * (a * a + b * b));
//
//        rigid_X = X;
//        rigid_Y = Y;
//        rigid_Theta = Theta;
//
//        // Remove rigid components (translation + rotation) from displacement
//        VectorXd delta_x_corr = delta_x.array() - rigid_X;
//        VectorXd delta_y_corr = delta_y.array() - rigid_Y;
//        delta_x_corr.array() += rigid_Theta * points.col(1).array();
//        delta_y_corr.array() -= rigid_Theta * points.col(0).array();
//
//        // Compute 5 elastic deformation components
//        double Mx = (delta_x_corr(0) - delta_x_corr(1)
//            - delta_x_corr(2) + delta_x_corr(3)) / (2.0 * a);
//
//        double My = (delta_y_corr(0) + delta_y_corr(1)
//            - delta_y_corr(2) - delta_y_corr(3)) / (2.0 * b);
//
//        double S = (delta_x_corr(0) + delta_x_corr(1)
//            - delta_x_corr(2) - delta_x_corr(3)) / (4.0 * b)
//            + (delta_y_corr(0) - delta_y_corr(1)
//                - delta_y_corr(2) + delta_y_corr(3)) / (4.0 * a);
//
//        double Tx = (-delta_x_corr(0) + delta_x_corr(1)
//            - delta_x_corr(2) + delta_x_corr(3)) / (a * b);
//
//        double Ty = (-delta_y_corr(0) + delta_y_corr(1)
//            - delta_y_corr(2) + delta_y_corr(3)) / (a * b);
//
//        // Store as 1x5 row vector
//        D = RowVectorXd::Zero(N_U);
//        D(0, 0) = Mx;
//        D(0, 1) = My;
//        D(0, 2) = S;
//        D(0, 3) = Tx;
//        D(0, 4) = Ty;
//
//        std::cout << "[DEBUG] D (UM) = " << D << std::endl;
//    }
//
//    void optimize() {
//        const int nVar = 2 * N_P + 1;                        // 13 + 13 + 1 = 27 (P + z + ¦Ø)
//        const int nConstr = 2 * N_U + N_F + 1 + 2 * N_P;     // 10 + 16 + 1 + 26 =53
//
//
//        // ===== Hessian£ºAdd L2 regularization on P =====
//        MatrixXd H_dense = MatrixXd::Zero(nVar, nVar);
//        if (L2_REG > 0.0) {
//            H_dense.block(0, 0, N_P, N_P) = 2.0 * L2_REG * MatrixXd::Identity(N_P, N_P);
//        }
//        SparseMatrix<double> H = H_dense.sparseView();
//        H.makeCompressed();
//
//        // ===== Objective function =====
//        VectorXd q = VectorXd::Zero(nVar);
//        q(2 * N_P) = 1.0;
//
//        if (L1_REG > 0.0) {
//            q.segment(N_P, N_P) = L1_REG * VectorXd::Ones(N_P);
//        }
//
//        // ===== Constraint matrix A, lower, upper =====
//        MatrixXd A_dense = MatrixXd::Zero(nConstr, nVar);
//        VectorXd lower = VectorXd::Constant(nConstr, -std::numeric_limits<double>::infinity());
//        VectorXd upper = VectorXd::Constant(nConstr, std::numeric_limits<double>::infinity());
//
//
//        int row = 0;
//        // 1) C*P - D ¡Ü ¦Ø  ¡ú [ C | -1 ] x ¡Ü D
//        for (int i = 0; i < N_U; ++i, ++row) {
//            A_dense.block(row, 0, 1, N_P) = C.row(i);
//            A_dense(row, 2 * N_P) = -1.0;
//            upper(row) = D(0, i);
//        }
//        // 2) -C*P + D ¡Ü ¦Ø ¡ú [ -C | -1 ] x ¡Ü -D
//        for (int i = 0; i < N_U; ++i, ++row) {
//            A_dense.block(row, 0, 1, N_P) = -C.row(i);
//            A_dense(row, 2 * N_P) = -1.0;
//            upper(row) = -D(0, i);
//        }
//
//        // 3) F_min ¡Ü ¦«P ¡Ü F_max
//        const double EPS_POS = 1e-3;
//        for (int i = 0; i < N_F; ++i, ++row) {
//            A_dense.block(row, 0, 1, N_P) = Lambda.row(i);  // ¦«P
//            lower(row) = (std::max)(F_min, EPS_POS);
//            upper(row) = F_max;
//        }
//
//        // 4) ¦Ø ¡Ý 0  
//        A_dense(row, 2 * N_P) = 1.0;
//        lower(row) = 0.0;
//        ++row;
//
//        // 5) P_i <= z_i and -P_i <= z_i 
//        for (int i = 0; i < N_P; ++i, ++row) {
//            A_dense(row, i) = 1.0;
//            A_dense(row, N_P + i) = -1.0;
//            upper(row) = 0.0;
//
//        }
//        for (int i = 0; i < N_P; ++i, ++row) {
//            A_dense(row, i) = -1.0;
//            A_dense(row, N_P + i) = -1.0;
//            upper(row) = 0.0;
//
//        }
//
//        // Convert matrices to sparse format
//        SparseMatrix<double> A = A_dense.sparseView();
//        A.makeCompressed();
//
//        // ===== Call OSQP solver =====
//        OsqpEigen::Solver solver;
//        solver.settings()->setWarmStart(true);
//        solver.settings()->setAdaptiveRho(true);
//        solver.settings()->setMaxIteration(100000);
//        solver.settings()->setPolish(true);
//        solver.settings()->setAbsoluteTolerance(1e-2);
//        solver.settings()->setRelativeTolerance(1e-2);
//        solver.settings()->setAlpha(1.6);
//        //solver.settings()->setRho(0.1);
//
//        solver.data()->setNumberOfVariables(nVar);
//        solver.data()->setNumberOfConstraints(nConstr);
//
//        if (!solver.data()->setHessianMatrix(H)) throw runtime_error("setHessianMatrix failed");
//        if (!solver.data()->setGradient(q))      throw runtime_error("setGradient failed");
//        if (!solver.data()->setLinearConstraintsMatrix(A)) throw runtime_error("setA failed");
//        if (!solver.data()->setLowerBound(lower)) throw runtime_error("setLowerBound failed");
//        if (!solver.data()->setUpperBound(upper)) throw runtime_error("setUpperBound failed");
//
//        if (!solver.initSolver()) throw std::runtime_error("Failed to initialize OSQP solver");
//
//        auto status = solver.solveProblem();
//        if (status != OsqpEigen::ErrorExitFlag::NoError)
//            throw std::runtime_error("Solver did not terminate successfully");
//        VectorXd x = solver.getSolution();
//        if (x.size() != nVar || x.hasNaN()) throw std::runtime_error("Invalid solution");
//
//
//        // Results
//        P = x.segment(0, N_P);
//        omega = x(2 * N_P);
//        U = (C * P).transpose();
//        F = Lambda * P;
//
//    }
//    void computePredictedCornerDisplacements() {
//        // U  
//        const double Mx = U(0, 0), My = U(0, 1), S = U(0, 2), Tx = U(0, 3), Ty = U(0, 4);
//
//        const double a = points(0, 0) - points(1, 0);
//        const double b = points(0, 1) - points(2, 1);
//        const double a2 = 0.5 * a;
//        const double b2 = 0.5 * b;
//        const double ab2 = 0.5 * a * b;
//
//        // 1) Pure "elastic" displacement (rigid-body components removed) 
//        const double dx1 = +a2 * Mx + b2 * S - ab2 * Tx;
//        const double dx2 = -a2 * Mx + b2 * S + ab2 * Tx;
//        const double dx3 = -a2 * Mx - b2 * S - ab2 * Tx;
//        const double dx4 = +a2 * Mx - b2 * S + ab2 * Tx;
//
//        const double dy1 = +b2 * My + a2 * S - ab2 * Ty;
//        const double dy2 = +b2 * My - a2 * S + ab2 * Ty;
//        const double dy3 = -b2 * My - a2 * S - ab2 * Ty;
//        const double dy4 = -b2 * My + a2 * S + ab2 * Ty;
//
//        dx_pred.resize(N_POINTS); dy_pred.resize(N_POINTS);
//        dx_pred << dx1, dx2, dx3, dx4;
//        dy_pred << dy1, dy2, dy3, dy4;
//
//        // 2) Add back rigid-body translation and rotation 
//        for (int i = 0; i < N_POINTS; ++i) {
//            double xi = points(i, 0), yi = points(i, 1);
//            dx_pred(i) += -rigid_Theta * yi + rigid_X;
//            dy_pred(i) += rigid_Theta * xi + rigid_Y;
//        }
//    }
//
//
//    void report() {
//        cout.setf(std::ios::fixed); cout.precision(6);
//
//        cout << "\n=== Optimization Results ===\n";
//        cout << "omega* = " << omega << "\n";
//
//        cout << "\nU (fitted) vs D (target):\n";
//        for (int i = 0; i < N_U; ++i) {
//            cout << "  U[" << i << "] = " << setw(10) << U(0, i)
//                << "   D[" << i << "] = " << setw(10) << D(0, i)
//                << "   |err| = " << setw(10) << fabs(U(0, i) - D(0, i)) << "\n";
//        }
//        // === Print P (13x1) ===
//        {
//            std::streamsize old_prec = cout.precision();
//            cout << std::setprecision(12);
//
//            cout << "\nP vector (13x1):\n  [ ";
//            for (int i = 0; i < N_P; ++i) {
//                cout << P(i) << (i < N_P - 1 ? ", " : "");
//            }
//            cout << " ]\n";
//
//            cout << std::setprecision(old_prec);
//        }
//
//        cout << "\nF = Lambda * P (1x16):\n  [ ";
//        for (int i = 0; i < N_F; ++i)
//            cout << setw(8) << F(i) << (i < N_F - 1 ? ", " : "");
//        cout << " ]\n";
//
//
//        computePredictedCornerDisplacements();
//        cout << "\nCorner Displacements (observed vs predicted):\n";
//        for (int i = 0; i < N_POINTS; ++i) {
//            cout << "  P" << (i + 1) << ": "
//                << "Obs(" << delta_x(i) << ", " << delta_y(i) << ")  "
//                << "Pred(" << dx_pred(i) << ", " << dy_pred(i) << ")\n";
//        }
//    }
//};
//
//int main() {
//    try {
//        // Read C (5x13) and Lambda (16x13)
//        cout << "[DEBUG] Loading C (5x13) and Lambda (16x13)...\n";
//        MatrixXd C = DeformationOptimizer::readCSV("C_matrix_2.csv");
//        MatrixXd Lambda = DeformationOptimizer::readCSV("Lambda_matrix_2.csv");
//        cout << "[DEBUG] C: " << C.rows() << "x" << C.cols() << "\n";
//        cout << "[DEBUG] Lambda: " << Lambda.rows() << "x" << Lambda.cols() << "\n";
//
//
//        // Coordinates of the four corner points
//        MatrixXd points(N_POINTS, 2);
//        // Assume rectangle width a = 1, height b = 1
//        double scaleX = 0.1;
//        double scaleY = 0.1;
//
//        points <<
//            5 * scaleX, 5 * scaleY,
//            -5 * scaleX, 5 * scaleY,
//            -5 * scaleX, -5 * scaleY,
//            5 * scaleX, -5 * scaleY;
//
//        // Observed displacements (example)
//        VectorXd delta_x(N_POINTS), delta_y(N_POINTS);
//        delta_x << 0.12, -0.09, -0.08, 0.11;
//        delta_y << 0.08, 0.07, -0.06, -0.075;
//
//        DeformationOptimizer opt(C, Lambda, points, delta_x, delta_y, 0.0, 130.0);
//        cout << "\n=== Optimization ===\n";
//        opt.fitDeformation();
//        opt.optimize();
//        opt.report();
//    }
//
//    catch (const exception& e) {
//        cerr << "Caught exception: " << e.what() << endl;
//        return 1;
//    }
//    catch (...) {
//        cerr << "Unknown exception!" << endl;
//        return 1;
//    }
//    return 0;
//}
//
//

//#include <fstream>
//#include <sstream>
//#include <iomanip>
//#include <vector>
//#include <cmath>
//#include <stdexcept>
//#include <Eigen/Dense>
//#include <OsqpEigen/OsqpEigen.h>
//#include <algorithm>
//
//using namespace std;
//using namespace Eigen;
//
//#define N_POINTS 4
//#define N_F 16
//#define N_U 5
//#define F_MIN 0
//#define F_MAX 130
//#define L1_REG 0.001
//#define L2_REG 0.01
//#define OMEGA_THRESHOLD 0.05  
//
//class DeformationOptimizer {
//private:
//    MatrixXd C;
//    MatrixXd points;
//    VectorXd delta_x, delta_y;
//
//    double rigid_X = 0.0;
//    double rigid_Y = 0.0;
//    double rigid_Theta = 0.0;
//
//    MatrixXd D;
//    MatrixXd F;
//    MatrixXd U;
//    double omega;
//
//    VectorXd dx_pred;
//    VectorXd dy_pred;
//
//public:
//    DeformationOptimizer(const MatrixXd& C_,
//        const MatrixXd& points_,
//        const VectorXd& delta_x_,
//        const VectorXd& delta_y_,
//        double omega_threshold = OMEGA_THRESHOLD)  
//        : C(C_), points(points_), delta_x(delta_x_), delta_y(delta_y_), omega(omega_threshold) {
//        if (C.rows() != N_F || C.cols() != N_U) {
//            throw runtime_error("C matrix size incorrect (must be 16 x 5).");
//        }
//        if (points.rows() != N_POINTS || points.cols() != 2 ||
//            delta_x.size() != N_POINTS || delta_y.size() != N_POINTS) {
//            throw runtime_error("points must be 4x2, delta_x/delta_y must be 4x1.");
//        }
//
//        dx_pred = VectorXd::Zero(N_POINTS);
//        dy_pred = VectorXd::Zero(N_POINTS);
//    }
//    // Set the omega threshold
//    void setOmegaThreshold(double threshold) {
//        omega = threshold;
//    }
//
//    double getOmegaThreshold() const {
//        return omega;
//    }
//
//    static MatrixXd readCSV(const string& filename) {
//        ifstream file(filename);
//        if (!file.is_open()) {
//            throw runtime_error("Failed to open file: " + filename);
//        }
//        vector<vector<double>> data;
//        string line;
//        while (getline(file, line)) {
//            stringstream ss(line);
//            vector<double> row;
//            string cell;
//            while (getline(ss, cell, ',')) {
//                try {
//                    row.push_back(stof(cell));
//                }
//                catch (...) {
//                    throw runtime_error("CSV contains invalid numeric value");
//                }
//            }
//            data.push_back(row);
//        }
//
//        int rows = data.size();
//        int cols = data[0].size();
//        MatrixXd mat(rows, cols);
//        for (int i = 0; i < rows; ++i) {
//            if (data[i].size() != (size_t)cols) {
//                throw runtime_error("CSV row length inconsistent");
//            }
//            for (int j = 0; j < cols; ++j) {
//                mat(i, j) = data[i][j];
//            }
//        }
//        return mat;
//    }
//
//    void fitDeformation() {
//        double a = points(0, 0) - points(1, 0);
//        double b = points(0, 1) - points(2, 1);
//
//        double dx1 = delta_x(0), dy1 = delta_y(0);
//        double dx2 = delta_x(1), dy2 = delta_y(1);
//        double dx3 = delta_x(2), dy3 = delta_y(2);
//        double dx4 = delta_x(3), dy4 = delta_y(3);
//
//        // Compute rigid translation and rotation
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
//        // Remove rigid translation from observed displacements
//        VectorXd delta_x_corr = delta_x.array() - X;
//        VectorXd delta_y_corr = delta_y.array() - Y;
//
//        // Compute elastic deformation components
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
//        D = MatrixXd::Zero(1, N_U);
//        D(0, 0) = Mx;
//        D(0, 1) = My;
//        D(0, 2) = S;
//        D(0, 3) = Tx;
//        D(0, 4) = Ty;
//        std::cout << "[DEBUG] D vector = " << D << std::endl;
//    }
//
//    void optimize() {
//        OsqpEigen::Solver solver;
//        solver.settings()->setMaxIteration(5000);
//        solver.settings()->setAbsoluteTolerance(1e-4);  
//        solver.settings()->setRelativeTolerance(1e-4);  
//        solver.settings()->setWarmStart(true);
//        solver.settings()->setPolish(true);
//        solver.settings()->setPolishRefineIter(5);  // add polish iterations
//        solver.settings()->setSigma(1e-6);  // Reducing sigma stability
//
//        solver.settings()->setAdaptiveRho(true);  // Abandoned adaptive rho
//        solver.settings()->setAlpha(1.6); 
//
//        solver.settings()->setRho(0.1);  
//
//        solver.data()->setNumberOfVariables(N_F);
//        solver.data()->setNumberOfConstraints(N_U + N_F); // Correction Constraint Quantity
//        // Construct matrix P
//
//        SparseMatrix<double> P;
//        MatrixXd P_dense = MatrixXd::Zero(N_F, N_F);
//        for (int i = 0; i < N_F; ++i) {
//            P_dense(i, i) = 2.0 * L2_REG; 
//        }
//
//
//        // Make sure P matrix is ​​positive
//        double min_eigenval = 1e-8;
//        for (int i = 0; i < N_F; ++i) {
//            P_dense(i, i) = std::max(P_dense(i, i), min_eigenval);
//        }
//
//        P = P_dense.sparseView();
//        P.makeCompressed();
//
//        VectorXd q = VectorXd::Zero(N_F);
//        for (int i = 0; i < N_F; ++i) {
//            q(i) = L1_REG;
//        }
//
//        MatrixXd A_constr = MatrixXd::Zero(N_U + N_F, N_F);
//        for (int i = 0; i < N_U; ++i) {
//            for (int j = 0; j < N_F; ++j) {
//                A_constr(i, j) = C(j, i);
//            }
//        }
//
//        for (int i = 0; i < N_F; ++i) {
//            A_constr(N_U + i, i) = 1.0;
//        }
//        SparseMatrix<double> A_sparse = A_constr.sparseView();
//        A_sparse.makeCompressed();
//
//        VectorXd lowerBound = VectorXd::Zero(N_U + N_F);
//        VectorXd upperBound = VectorXd::Zero(N_U + N_F);
//
//        for (int i = 0; i < N_U; ++i) {
//            lowerBound(i) = D(0, i) - omega;
//            upperBound(i) = D(0, i) + omega;
//        }
//
//
//
//        for (int i = 0; i < N_F; ++i) {
//            lowerBound(N_U + i) = F_MIN;
//            upperBound(N_U + i) = F_MAX;
//        }
//
//        solver.data()->setHessianMatrix(P);
//        solver.data()->setGradient(q);
//        solver.data()->setLinearConstraintsMatrix(A_sparse);
//        solver.data()->setLowerBound(lowerBound);
//        solver.data()->setUpperBound(upperBound);
//
//        if (!solver.initSolver()) {
//            throw runtime_error("Failed to initialize solver");
//        }
//
//        auto exit_flag = solver.solveProblem();
//        VectorXd solution = solver.getSolution();
//        // Solution validity check
//        if (solution.size() != N_F) {
//            throw std::runtime_error("Solution size mismatch");
//        }
//        if (solution.hasNaN()) {
//            throw std::runtime_error("Solution contains NaN values");
//        }
//
//        if ((solution.array().abs() > 1e8).any()) {  
//            throw std::runtime_error("Solution values too large, possibly unbounded");
//        }
//
//        
//        F = solution.transpose();
//
//        //Post-processing
//        F = F.unaryExpr([](double x) {
//            return (std::abs(x) < 1e-8) ? 0.0 : ((x) > (1e-6) ? (x) : (1e-6));
//            });
//
//        U = F * C;
//    }
//
//
//    void computePredictedCornerDisplacements() {
//        double Mx_fit = U(0, 0);
//        double My_fit = U(0, 1);
//        double S_fit = U(0, 2);
//        double Tx_fit = U(0, 3);
//        double Ty_fit = U(0, 4);
//
//        double a = points(0, 0) - points(1, 0);
//        double b = points(0, 1) - points(2, 1);
//
//        // Predicted displacement with correction
//        double dx1_corr_fit = Mx_fit * a + S_fit * b - Tx_fit * (a * b);
//        double dy1_corr_fit = My_fit * b + S_fit * a - Ty_fit * (a * b);
//
//        double dx2_corr_fit = -Mx_fit * a + S_fit * b + Tx_fit * (a * b);
//        double dy2_corr_fit = My_fit * b - S_fit * a + Ty_fit * (a * b);
//
//        double dx3_corr_fit = -Mx_fit * a - S_fit * b - Tx_fit * (a * b);
//        double dy3_corr_fit = -My_fit * b - S_fit * a - Ty_fit * (a * b);
//
//        double dx4_corr_fit = Mx_fit * a - S_fit * b + Tx_fit * (a * b);
//        double dy4_corr_fit = -My_fit * b + S_fit * a + Ty_fit * (a * b);
//
//        dx_pred(0) = dx1_corr_fit + rigid_X;
//        dy_pred(0) = dy1_corr_fit + rigid_Y;
//
//        dx_pred(1) = dx2_corr_fit + rigid_X;
//        dy_pred(1) = dy2_corr_fit + rigid_Y;
//
//        dx_pred(2) = dx3_corr_fit + rigid_X;
//        dy_pred(2) = dy3_corr_fit + rigid_Y;
//
//        dx_pred(3) = dx4_corr_fit + rigid_X;
//        dy_pred(3) = dy4_corr_fit + rigid_Y;
//    }
//
//    void report() {
//        cout.precision(6);
//        cout << fixed;
//
//        cout << "\n=== Optimization Results ===\n";
//
//        cout << "\nRigid Motion Parameters:\n";
//        cout << "  X (translation x): " << setw(10) << rigid_X << endl;
//        cout << "  Y (translation y): " << setw(10) << rigid_Y << endl;
//        cout << "  Theta (rotation):  " << setw(10) << rigid_Theta << endl;
//
//        cout << "\nOptimized Force Vector F (1x16):\n  [ ";
//        for (int i = 0; i < N_F; ++i) {
//            cout << setw(8) << F(0, i) << (i < N_F - 1 ? ", " : "");
//        }
//        cout << " ]" << endl;
//
//        cout << "\nFitted Elastic Deformation U (1x5) vs Target D (1x5):\n";
//        for (int i = 0; i < N_U; ++i) {
//            cout << "  U[" << i << "] = " << setw(10) << U(0, i)
//                << "   (Target D[" << i << "] = " << setw(10) << D(0, i)
//                << ")   Error = " << setw(10) << abs(U(0, i) - D(0, i)) << endl;
//        }
//
//        computePredictedCornerDisplacements();
//        cout << "\nCorner Displacements (original vs predicted):\n";
//        for (int i = 0; i < N_POINTS; ++i) {
//            cout << "  Point " << (i + 1) << ": "
//                << "Observed (dx, dy) = (" << setw(7) << delta_x(i)
//                << ", " << setw(7) << delta_y(i) << ")   "
//                << "Predicted (dx, dy) = (" << setw(7) << dx_pred(i)
//                << ", " << setw(7) << dy_pred(i) << ")" << endl;
//        }
//
//        cout << "\nMaximum Error Omega: " << omega << " (nondimensional)\n";
//    }
//};
//
//int main() {
//    try {
//        string csv_path = "C_matrix.csv";
//        cout << "[DEBUG] Loading C matrix...\n";
//        MatrixXd C = DeformationOptimizer::readCSV(csv_path);
//        cout << "[DEBUG] C matrix loaded: " << C.rows() << " x " << C.cols() << endl;
//        if (C.rows() != N_F || C.cols() != N_U) {
//            throw runtime_error("C matrix size incorrect, should be 16 x 5");
//        }
//
//        MatrixXd points(N_POINTS, 2);
//        points << 0.5, 0.5,
//            -0.5, 0.5,
//            -0.5, -0.5,
//            0.5, -0.5;
//
//        VectorXd delta_x(N_POINTS), delta_y(N_POINTS);
//        delta_x << 0.180, 0.185, 0.175, 0.192;
//        delta_y << 0.170, 0.179, 0.185, 0.188;
//
//        DeformationOptimizer optimizer(C, points, delta_x, delta_y);
//        cout << "[DEBUG] Current omega threshold: " << optimizer.getOmegaThreshold() << "\n";
//        cout << "\n=== Optimization Mode: include rigid translation ===\n";
//        optimizer.fitDeformation();
//        optimizer.optimize();
//        optimizer.report();
//    }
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
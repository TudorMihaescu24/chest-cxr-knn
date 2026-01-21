#include <iostream>
#include <vector>
#include "stdafx.h" 
#include "common.h" 
#include <opencv2/core/utils/logger.hpp>
#include <numeric>
#include <algorithm>

using namespace std;
using namespace cv; 

#define MAX_LINE_LEN 1024
#define TRAINED_CSV "sample/trained_labels_3.csv"

int nx[8] = { -1, 0, 1, 1, 1, 0, -1, -1 };
int ny[8] = { -1, -1, -1, 0, 1, 1, 1, 0 };




Mat_<uchar> median_filter(const Mat_<uchar>& src) {
    Mat_<uchar> dst = src.clone();

    for (int i = 0; i < src.rows; i++) {
        for (int j = 0; j < src.cols; j++) {
            vector<uchar> med;
            med.push_back(src(i, j));

            for (int k = 0; k < 8; k++) {
                int x = j + nx[k];
                int y = i + ny[k];

                int x_c = max(0, min(x, src.cols - 1));
                int y_c = max(0, min(y, src.rows - 1));

                med.push_back(src(y_c, x_c));
            }

            sort(med.begin(), med.end());
            dst(i, j) = med[4]; 
        }
    }
    return dst;
}

int calc_otsu_thresholding(Mat_<uchar> img) {
    vector<float> hist(256, 0);
    for (int i = 0; i < img.rows; i++)
        for (int j = 0; j < img.cols; j++)
            hist[img(i, j)]++;

    int size = img.rows * img.cols;
    float sumTotal = 0;
    for (int i = 0; i < 256; i++) {
        hist[i] /= static_cast<float>(size);
        sumTotal += i * hist[i];
    }

    float w1 = 0, w2 = 0;
    float sum1 = 0;
    float maxVariance = 0;
    int optimalThreshold = 0;

    for (int T = 0; T < 256; T++) {
        w1 += hist[T];
        if (w1 == 0) continue; 
        w2 = 1.0f - w1;
        if (w2 == 0) break;    

        sum1 += T * hist[T];

        float mu1 = sum1 / w1;
        float mu2 = (sumTotal - sum1) / w2;

        float variance = w1 * w2 * (mu1 - mu2) * (mu1 - mu2);

        if (variance > maxVariance) {
            maxVariance = variance;
            optimalThreshold = T;
        }
    }
    return optimalThreshold;
}

void opening(Mat_<uchar>& img) {
    Mat_<uchar> eroded = img.clone();
    for (int i = 0; i < img.rows; i++) {
        for (int j = 0; j < img.cols; j++) {
            bool fit = true;
            if (img(i, j) == 0) fit = false; 
            for (int k = 0; k < 8; k++) {
                int x = j + nx[k];
                int y = i + ny[k];
                if (x >= 0 && y >= 0 && x < img.cols && y < img.rows) {
                    if (img(y, x) == 0) {
                        fit = false;
                        break;
                    }
                }
            }
            eroded(i, j) = fit ? 255 : 0;
        }
    }

    Mat_<uchar> dilated = eroded.clone();
    for (int i = 0; i < img.rows; i++) {
        for (int j = 0; j < img.cols; j++) {
            bool hit = false;
            if (eroded(i, j) == 255) hit = true;
            for (int k = 0; k < 8; k++) {
                int x = j + nx[k];
                int y = i + ny[k];
                if (x >= 0 && y >= 0 && x < img.cols && y < img.rows) {
                    if (eroded(y, x) == 255) {
                        hit = true;
                        break;
                    }
                }
            }
            dilated(i, j) = hit ? 255 : 0;
        }
    }

    img = dilated;
}

Mat_<uchar>midpoint_elipse_algorithm(int rx, int ry, int xc, int yc) {
    Mat_<uchar> img(640, 640);
    img.setTo(0);
    int size = 0;
    long long rx2 = (long long)rx * rx;
    long long ry2 = (long long)ry * ry;
    long long rx2ry2 = rx2 * ry2;

    for (int i = 0; i < img.rows; i++) {
        for (int j = 0; j < img.cols; j++) {
            long long x = j - xc;
            long long y = i - yc;
            if ((ry2 * x * x + rx2 * y * y) <= rx2ry2) {
                img(i, j) = 255;
                size++;
            }
        }
    }
    return img;
}

Mat_<float> local_binary_pattern(const Mat_<uchar>& img, const Mat_<uchar>& mask, const vector<int>& bins) {
    Mat_<int> lbp_int = Mat_<int>::zeros(1, 59); 
    int total_pixels = 0;

    for (int i = 1; i < img.rows - 1; i++) {
        for (int j = 1; j < img.cols - 1; j++) {
            if (mask(i, j) == 255) {
                uchar center = img(i, j);
                int code = 0;
                for (int k = 0; k < 8; k++) {
                    int x = j + nx[k];
                    int y = i + ny[k];
                    if (img(y, x) >= center) code |= (1 << k);
                }
                lbp_int(0, bins[code])++;
                total_pixels++;
            }
        }
    }

    Mat_<float> lbp_norm;
    lbp_int.convertTo(lbp_norm, CV_32F);
    if (total_pixels > 0) {
        lbp_norm /= (float)total_pixels;
    }
    
    float sum_features = 0;
    for (int i = 0; i < lbp_norm.cols; i++) {
        if (lbp_norm(0, i) > 0.0001f) {
            sum_features += lbp_norm(0, i);
        }
    }
    
    return lbp_norm;
}

void process_image(Mat_<uchar>& img) {
    img = median_filter(img);

    int T = calc_otsu_thresholding(img);

    for (int i = 0; i < img.rows; i++) {
        for (int j = 0; j < img.cols; j++) {
            img(i, j) = img(i, j) > T ? 255 : 0;
        }
    }

    opening(img);
    
}

vector<int> calculate_transition_vector()
{
    vector<int> arr(256, 58);

    int next_bin = 0;

    for (int value = 0; value < 256; value++)
    {
        int transition = 0;
        for (int bit = 0; bit < 8; bit++)
        {
            bool current_bit = (value >> bit) & 1;
            bool next_bit = (value >> ((bit + 1) % 8)) & 1;

            if (current_bit != next_bit)
            {
                transition++;
            }
        }

        if (transition <= 2)
        {
            arr[value] = next_bin;
            next_bin++;
        }
    }

    return arr;
}

void train_kmeans(vector<int> bins_indexes) {
    FILE* file = fopen("sample/train.csv", "r");
    FILE* trained_csv = fopen(TRAINED_CSV, "w");

    fprintf(trained_csv, "Label");
    for (int i = 0; i < 59; i++) fprintf(trained_csv, ",Bin%d", i);
    fprintf(trained_csv, "\n");

    char fline[MAX_LINE_LEN];
    fgets(fline, MAX_LINE_LEN, file); 

    char image_name[256];
    int result;
    int idx = 0;

    Ptr<CLAHE> clahe = createCLAHE();
    clahe->setClipLimit(2.0);
    clahe->setTilesGridSize(Size(8, 8));

    while (fgets(fline, MAX_LINE_LEN, file) != NULL)
    {
        if (idx % 100 == 0) cout << "Processing: " << idx << ". " << image_name << endl;

        sscanf(fline, "%[^,],%d", image_name, &result);

        char fname[512];
        sprintf(fname, "sample/train/%s", image_name);
        Mat_<uchar> img = imread(fname, IMREAD_GRAYSCALE);

        char mask_fname[512];
        sprintf(mask_fname, "sample/train/masks/%s", image_name);
        Mat_<uchar> dataset_mask = imread(mask_fname, IMREAD_GRAYSCALE);
        
        img = median_filter(img);

        Mat_<uchar> enhanced_img;
        clahe->apply(img, enhanced_img);

        int T = calc_otsu_thresholding(enhanced_img);
        Mat_<uchar> bin_img = enhanced_img.clone();
        for (int i = 0; i < bin_img.rows; i++) {
            for (int j = 0; j < bin_img.cols; j++) {
                bin_img(i, j) = enhanced_img(i, j) <= T ? 255 : 0;
            }
        }

        opening(bin_img);

        Mat_<uchar> final_mask;
        bitwise_and(dataset_mask, bin_img, final_mask);

        auto lbp = local_binary_pattern(enhanced_img, final_mask, bins_indexes);

        fprintf(trained_csv, "%d", result);
        for (int i = 0; i < 59; i++) {
            fprintf(trained_csv, ",%f", lbp(0, i));
        }
        fprintf(trained_csv, "\n");
        idx++;
    }

    fclose(file);
    fclose(trained_csv);
}

pair<Mat_<float>, Mat_<int>> read_training_csv()
{
    FILE* file = fopen(TRAINED_CSV, "r");
   
    Mat_<float> X(0,59); 
    Mat_<int> y(0,1); 

    char fline[MAX_LINE_LEN];
    fgets(fline, MAX_LINE_LEN, file);

    while (fgets(fline, MAX_LINE_LEN, file) != NULL)
    {
        char* token = strtok(fline, ",");
        if (token) {
            y.push_back(atoi(token));
        }

        Mat_<float> row(1, 59);
        for (int i = 0; i < 59; i++) {
            token = strtok(NULL, ",");
            row(0, i) = token ? (float)atof(token) : 0.0f;
        }
        X.push_back(row);
    }

    fclose(file);
    return { X, y };
}

int predict_knn(Mat_<float>& X, Mat_<int> y, Mat_<uchar> img, Mat_<uchar> mask, vector<int> bins_indexes, int K) {

    Mat_<float> currentLbp = local_binary_pattern(img, mask, bins_indexes);
    vector<pair<double, int>> v;

    for (int i = 0; i < X.rows; i++)
    {
        float dist = 0;
        for (int k = 0; k < currentLbp.cols; k++)
        {
            float sum = currentLbp(0, k) + X(i, k);
            if (sum > 1e-6f) {
                float diff = currentLbp(0, k) - X(i, k);
                dist += (diff * diff) / sum;
            }
        }
        v.emplace_back(dist, i);
    }
    sort(v.begin(), v.end());

    int max = 0;
    int indexMax = 0;
    vector<int> frequency(2);
    fill(frequency.begin(), frequency.end(), 0);

    for (int k = 0; k < K; k++)
    {
        auto current = v[k];
        int index = y(current.second);
        frequency[index]++;

        if (frequency[index] > max)
        {
            max = frequency[index];
            indexMax = index;
        }
    }

    return indexMax;
}

void eval_tests(vector<int> bins_indexes) {
    Mat_<int> C(2, 2);
    C.setTo(0);

    auto vals = read_training_csv();
    Mat_<float> X = vals.first;
    Mat_<int> y = vals.second;

    int K = 7;

    FILE* file = fopen("sample/test.csv", "r");
    char fline[MAX_LINE_LEN];
    fgets(fline, MAX_LINE_LEN, file);

    char image_name[512];
    int result;
    int idx = 0;

    Ptr<CLAHE> clahe = createCLAHE();
    clahe->setClipLimit(2.0);
    clahe->setTilesGridSize(Size(8, 8));

    while (fgets(fline, MAX_LINE_LEN, file) != NULL)
    {
        sscanf(fline, "%[^,],%d", image_name, &result);
        
        char fname[512];
        sprintf(fname, "sample/test/%s", image_name);
        Mat_<uchar> img = imread(fname, IMREAD_GRAYSCALE);
        if (img.empty()) continue;

        char mask_fname[512];
        sprintf(mask_fname, "sample/test/masks/%s", image_name);
        Mat_<uchar> dataset_mask = imread(mask_fname, IMREAD_GRAYSCALE);
      

        img = median_filter(img);

        Mat_<uchar> enhanced_img;
        clahe->apply(img, enhanced_img);

        int T = calc_otsu_thresholding(enhanced_img);
        Mat_<uchar> bin_img = enhanced_img.clone();
        for (int i = 0; i < bin_img.rows; i++) {
            for (int j = 0; j < bin_img.cols; j++) {
                bin_img(i, j) = enhanced_img(i, j) <= T ? 255 : 0;
            }
        }

        opening(bin_img);

        Mat_<uchar> final_mask;
        bitwise_and(dataset_mask, bin_img, final_mask);

        int guess = predict_knn(X, y, enhanced_img, final_mask, bins_indexes, K);

        C(result, guess)++;
        idx++;

        if (idx % 100 == 0) cout << "Tested: " << idx << endl;
    }

    fclose(file);

    cout << "Confusion Matrix:" << endl;
    cout << C << endl;

    int sum = 0;
    float accuracy = 0;
    for (int i = 0; i < C.rows; i++) {
        accuracy += C(i, i);
        for (int j = 0; j < C.cols; j++) sum += C(i, j);
    }

    accuracy /= sum * 1.0f;
    cout << "Accuracy: " << accuracy * 100 << "%" << endl;
}

void SaveImages()
{
    Mat_<uchar> img = imread("sample/train/COVID-2892.png", IMREAD_GRAYSCALE);
    Mat_<uchar> mask = imread("sample/train/masks/COVID-2892.png", IMREAD_GRAYSCALE);
    Ptr<CLAHE> clahe = createCLAHE();
    clahe->setClipLimit(2.0);
    clahe->setTilesGridSize(Size(8, 8));

    imwrite("plots/original_image.png", img);
    imwrite("plots/original_mask.png", mask);

    img = median_filter(img);
    imwrite("plots/median_filter_image.png", img);

    Mat_<uchar> enhanced_img;
    clahe->apply(img, enhanced_img);
    imwrite("plots/clache_image.png", enhanced_img);


    int T = calc_otsu_thresholding(enhanced_img);
    Mat_<uchar> bin_img = enhanced_img.clone();
    for (int i = 0; i < bin_img.rows; i++) {
        for (int j = 0; j < bin_img.cols; j++) {
            bin_img(i, j) = enhanced_img(i, j) <= T ? 255 : 0;
        }
    }
    imwrite("plots/otsu_image.png", bin_img);

    Mat_<uchar> opened_img = bin_img.clone();
    opening(opened_img);

    imwrite("plots/opening_image.png", opened_img);

    Mat_<uchar> final_mask;
    bitwise_and(mask, opened_img, final_mask);

    imwrite("plots/bitwise_and_image.png", final_mask);
}


int main()
{
    cv::utils::logging::setLogLevel(cv::utils::logging::LOG_LEVEL_FATAL);

	//SaveImages();

    cout << "===================================================" << endl;
    vector<int> bins_indexes = calculate_transition_vector();
    int option;
    cout << "Choose an option:\n1. Train KNN\n2. Evaluate KNN\n";
    cout << "===================================================" << endl;

    cin >> option;

    if(option == 2)
        eval_tests(bins_indexes);
    else
        train_kmeans(bins_indexes);

    return 0;
}
#ifndef BENCH_BENCH_H_
#define BENCH_BENCH_H_

// The training test bench, for any model: reads the training set, shuffles it with an explicit generator, runs epochs of
// batches through MODEL::step and dumps the weights. MODEL (written for the project: training/trainable_bench_model.h) says
// how many inputs and outputs a sample has, the batch size and the defaults, steps one sample, and loads and dumps weights.
//
// Run-time arguments, as key=value: epochs, seed, lr, shuffle (0/1), train (0/1), weights (a dump to start from), heldout
// (0/1), data (directory of the .dat files) and out (directory of the results). The data are train_x.dat and train_y.dat:
// one sample per line, values separated by blanks. If heldout_x.dat and heldout_y.dat are there too (and heldout is not 0),
// every epoch ends with a forward-only pass over them: the loss and, for a classifier, the accuracy on data that were not
// trained on.
//
// Results in out: order.txt (the sample order of every epoch, one line each), loss.txt (epoch and mean loss), heldout.txt
// (epoch, held-out loss and accuracy, -1 where there is none; epoch 0 is the initial weights),
// weights_initial/, weights_epoch_<n>/ and weights_final/ (the weight files in the text format of the firmware), and on
// stdout one line "epoch <n> loss <mean loss>" per epoch (and a progress table on stderr). The samples of an epoch that do
// not fill a batch are not used.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <vector>

#include "autograd/trainer_table.h"

namespace bench {

// splitmix64: fully specified, the same on every platform (std::shuffle is not)
struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed) {}
    uint64_t next() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
};

// Fisher-Yates
inline void shuffle(std::vector<int> &order, Rng &rng) {
    for (size_t i = order.size(); i > 1; i--) {
        const size_t j = rng.next() % i;
        const int swap = order[i - 1];
        order[i - 1] = order[j];
        order[j] = swap;
    }
}

inline void make_directory(const std::string &path) {
    mkdir(path.c_str(), 0777); // exists already: fine
}

// the values of a file with `columns` per line; returns the number of lines
inline size_t read_rows(const std::string &path, size_t columns, std::vector<double> &values) {
    std::ifstream file(path.c_str());
    if (!file) {
        fprintf(stderr, "ERROR: cannot read %s\n", path.c_str());
        exit(1);
    }
    std::string line;
    size_t rows = 0;
    while (std::getline(file, line)) {
        std::istringstream tokens(line);
        double value;
        size_t count = 0;
        while (tokens >> value) {
            values.push_back(value);
            count++;
        }
        if (count == 0) {
            continue; // blank line
        }
        if (count != columns) {
            fprintf(stderr, "ERROR: %s line %zu has %zu values, expected %zu\n", path.c_str(), rows + 1, count, columns);
            exit(1);
        }
        rows++;
    }
    return rows;
}

// the weights of one array in the text format of the firmware (comma separated), exact for up to 53 significant bits
template <class T> void dump_array(const std::string &path, const T *values, size_t count) {
    FILE *file = fopen(path.c_str(), "w");
    if (!file) {
        fprintf(stderr, "ERROR: cannot write %s\n", path.c_str());
        exit(1);
    }
    for (size_t i = 0; i < count; i++) {
        fprintf(file, i ? ", %.17g" : "%.17g", (double)values[i]);
    }
    fprintf(file, "\n");
    fclose(file);
}

// reads a dump written by dump_array (also what nnet::load_weights_from_txt reads); the number of values must be `count`
template <class T> void load_array(const std::string &path, T *values, size_t count) {
    std::ifstream file(path.c_str());
    if (!file) {
        fprintf(stderr, "ERROR: cannot read %s\n", path.c_str());
        exit(1);
    }
    std::string text;
    std::getline(file, text);
    std::istringstream tokens(text);
    std::string token;
    size_t read = 0;
    while (std::getline(tokens, token, ',')) {
        if (read < count) {
            values[read] = (T)strtod(token.c_str(), 0);
        }
        read++;
    }
    if (read != count) {
        fprintf(stderr, "ERROR: %s has %zu values, expected %zu\n", path.c_str(), read, count);
        exit(1);
    }
}

struct Args {
    int epochs;
    uint64_t seed;
    std::string weights; // a dump to start from instead of the converted weights
    bool has_learning_rate = false;
    double learning_rate = 0;
    bool shuffle = true;
    bool train = true;
    bool heldout = true;
    std::string data = "tb_data";
    std::string out = "train_out";
};

inline Args parse(int argc, char **argv, int default_epochs, uint64_t default_seed) {
    Args args;
    args.epochs = default_epochs;
    args.seed = default_seed;
    for (int i = 1; i < argc; i++) {
        const char *equal = strchr(argv[i], '=');
        if (!equal) {
            fprintf(stderr, "ERROR: argument %s is not key=value\n", argv[i]);
            exit(2);
        }
        const std::string key(argv[i], equal - argv[i]);
        const std::string value(equal + 1);
        if (key == "epochs") {
            args.epochs = atoi(value.c_str());
        } else if (key == "seed") {
            args.seed = strtoull(value.c_str(), 0, 10);
        } else if (key == "lr") {
            args.has_learning_rate = true;
            args.learning_rate = atof(value.c_str());
        } else if (key == "shuffle") {
            args.shuffle = atoi(value.c_str()) != 0;
        } else if (key == "train") {
            args.train = atoi(value.c_str()) != 0;
        } else if (key == "heldout") {
            args.heldout = atoi(value.c_str()) != 0;
        } else if (key == "weights") {
            args.weights = value;
        } else if (key == "data") {
            args.data = value;
        } else if (key == "out") {
            args.out = value;
        } else {
            fprintf(stderr, "ERROR: unknown argument %s (epochs, seed, lr, shuffle, train, weights, heldout, data, out)\n",
                    key.c_str());
            exit(2);
        }
    }
    return args;
}

// forward-only pass over a data set: mean loss, and the share of samples whose largest output is the largest label (or is the
// class that the label names, when it is one number: sparse labels)
template <class MODEL>
void evaluate(const std::vector<double> &x, const std::vector<double> &y, size_t samples, double &loss, double &accuracy) {
    double total = 0;
    size_t correct = 0;
    for (size_t i = 0; i < samples; i++) {
        double prediction[MODEL::n_outputs];
        total += MODEL::step(&x[i * MODEL::n_inputs], &y[i * MODEL::n_truth], false, false, prediction);
        int best = 0, expected = MODEL::n_truth == 1 && MODEL::n_outputs > 1 ? (int)y[i * MODEL::n_truth] : 0;
        for (int j = 1; j < MODEL::n_outputs; j++) {
            if (prediction[j] > prediction[best]) {
                best = j;
            }
            if (MODEL::n_truth > 1 && y[i * MODEL::n_truth + j] > y[i * MODEL::n_truth + expected]) {
                expected = j;
            }
        }
        correct += best == expected;
    }
    loss = total / (double)samples;
    accuracy = MODEL::classification ? (double)correct / (double)samples : -1.0;
}

template <class MODEL> int run(int argc, char **argv) {
    const Args args = parse(argc, argv, MODEL::default_epochs, MODEL::default_seed);
    MODEL::load_initial_weights();
    if (!args.weights.empty()) {
        MODEL::load_weights(args.weights);
    }
    if (args.has_learning_rate) {
        MODEL::set_learning_rate(args.learning_rate);
    }

    std::vector<double> x, y;
    const size_t samples = read_rows(args.data + "/train_x.dat", MODEL::n_inputs, x);
    if (read_rows(args.data + "/train_y.dat", MODEL::n_truth, y) != samples) {
        fprintf(stderr, "ERROR: train_x.dat and train_y.dat have different numbers of samples\n");
        return 1;
    }
    const size_t batches = samples / MODEL::batch_size;
    if (batches == 0) {
        fprintf(stderr, "ERROR: %zu samples do not fill a batch of %d\n", samples, (int)MODEL::batch_size);
        return 1;
    }

    std::vector<double> held_x, held_y;
    size_t held_samples = 0;
    if (args.heldout && std::ifstream((args.data + "/heldout_x.dat").c_str()) &&
        std::ifstream((args.data + "/heldout_y.dat").c_str())) {
        held_samples = read_rows(args.data + "/heldout_x.dat", MODEL::n_inputs, held_x);
        if (read_rows(args.data + "/heldout_y.dat", MODEL::n_truth, held_y) != held_samples) {
            fprintf(stderr, "ERROR: heldout_x.dat and heldout_y.dat have different numbers of samples\n");
            return 1;
        }
    }

    make_directory(args.out);
    MODEL::dump_weights(args.out + "/weights_initial");
    FILE *order_file = fopen((args.out + "/order.txt").c_str(), "w");
    FILE *loss_file = fopen((args.out + "/loss.txt").c_str(), "w");
    FILE *heldout_file = held_samples ? fopen((args.out + "/heldout.txt").c_str(), "w") : 0;
    if (!order_file || !loss_file || (held_samples && !heldout_file)) {
        fprintf(stderr, "ERROR: cannot write into %s\n", args.out.c_str());
        return 1;
    }

    std::vector<int> order(samples);
    for (size_t i = 0; i < samples; i++) {
        order[i] = (int)i;
    }
    double held_loss = -1, held_accuracy = -1;
    if (held_samples) {
        evaluate<MODEL>(held_x, held_y, held_samples, held_loss, held_accuracy);
        fprintf(heldout_file, "0 %.10f %.10f\n", held_loss, held_accuracy);
    }
    autograd::print_table_header(std::cerr);
    Rng rng(args.seed);
    for (int epoch = 1; epoch <= args.epochs; epoch++) {
        if (args.shuffle) {
            shuffle(order, rng);
        }
        for (size_t i = 0; i < samples; i++) {
            fprintf(order_file, i ? " %d" : "%d", order[i]);
        }
        fprintf(order_file, "\n");

        double total = 0;
        for (size_t b = 0; b < batches; b++) {
            for (int s = 0; s < (int)MODEL::batch_size; s++) {
                const size_t index = (size_t)order[b * MODEL::batch_size + s];
                const bool last = s == (int)MODEL::batch_size - 1;
                total +=
                    MODEL::step(&x[index * MODEL::n_inputs], &y[index * MODEL::n_truth], args.train, args.train && last);
            }
        }
        const double mean = total / (double)(batches * MODEL::batch_size);
        printf("epoch %d loss %.10f\n", epoch, mean);
        fprintf(loss_file, "%d %.10f\n", epoch, mean);
        MODEL::dump_weights(args.out + "/weights_epoch_" + std::to_string(epoch));
        if (held_samples) {
            evaluate<MODEL>(held_x, held_y, held_samples, held_loss, held_accuracy);
            fprintf(heldout_file, "%d %.10f %.10f\n", epoch, held_loss, held_accuracy);
        }
        autograd::print_table_row(std::cerr, epoch, (int)(batches * MODEL::batch_size), mean, held_loss, held_accuracy);
    }
    autograd::print_table_footer(std::cerr);
    MODEL::dump_weights(args.out + "/weights_final");
    fclose(order_file);
    fclose(loss_file);
    if (heldout_file) {
        fclose(heldout_file);
    }
    return 0;
}

} // namespace bench

#endif

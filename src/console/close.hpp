/*
    Egaroucid Project

    @file close.hpp
        Closing process for Egaroucid
    @date 2021-2026
    @author Takuto Yamana
    @license GPL-3.0-or-later
*/

#pragma once
#include <iostream>
#include "./../engine/engine_all.hpp"
#include "option.hpp"
#include "state.hpp"

void close(State *state, Options *options) {
#ifndef NO_BOOK
    if (state->book_changed)
        book.save_egbk3(options->book_file, options->book_file + ".bak");
#endif
    std::exit(0);
}